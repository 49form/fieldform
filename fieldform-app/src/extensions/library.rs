// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The library: the documents in the two extensions folders, each read once per scan (§5).
//!
//! **A scan never writes.** It reads each file as a definition and lists it in one of four
//! states, and a file that cannot be inserted is still listed, with the reason, rather than left
//! out: a file that is silently missing from a menu is a file somebody spends an afternoon
//! looking for.

use super::definition::{Definition, Unreadable};
use std::path::{Path, PathBuf};

/// Which folder an entry came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Origin {
    /// Beside the application, read-only; the built-in groups live here.
    Bundled,
    /// The person's own, beside their settings.
    User,
}

/// What an entry can do, as the library lists it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum State {
    /// One output: inserts as rows now, and as one block once the packed instance is built.
    Ready,
    /// Several bodies and no output (O3): inserts as rows and only as rows.
    RowsOnly,
    /// It names something this build does not know, said as what: a block kind, a format.
    NeedsNewerBuild(String),
    /// The reader's own message.
    DoesNotOpen(String),
}

/// One file in a folder.
#[derive(Clone, Debug)]
pub(crate) struct Entry {
    /// The subfolder it is in, or `None` for a file directly in the folder.
    pub(crate) group: Option<String>,
    /// The file's name without its extension.
    pub(crate) name: String,
    pub(crate) origin: Origin,
    pub(crate) path: PathBuf,
    pub(crate) state: State,
    /// The file read as a definition, when it could be.
    pub(crate) definition: Option<Definition>,
    /// A user entry with the group and name of a bundled one, which it hides.
    pub(crate) hides_bundled: bool,
}

impl Entry {
    /// `Group/Name`, or `Name` for an ungrouped entry: what `extension name=` takes.
    pub(crate) fn key(&self) -> String {
        match &self.group {
            Some(group) => format!("{group}/{}", self.name),
            None => self.name.clone(),
        }
    }

    /// `Group › Name`, as the palette lists it.
    pub(crate) fn label(&self) -> String {
        match &self.group {
            Some(group) => format!("{group} \u{203a} {}", self.name),
            None => self.name.clone(),
        }
    }

    /// The console line that inserts it, which is also the dim text on its menu row.
    pub(crate) fn console_line(&self) -> String {
        format!("extension name=\"{}\"", self.key())
    }

    /// Whether it can be inserted, or why not, in the words the menu's hover and the console
    /// say.
    pub(crate) fn insertable(&self) -> Result<(), String> {
        match &self.state {
            State::Ready | State::RowsOnly => Ok(()),
            State::NeedsNewerBuild(what) => Err(format!("{} needs a newer build: {what}.", self.name)),
            State::DoesNotOpen(why) => Err(format!("{} does not open: {why}.", self.name)),
        }
    }

    /// The state as one word or phrase, for the listing.
    pub(crate) fn state_words(&self) -> String {
        match &self.state {
            State::Ready => "ready".to_string(),
            State::RowsOnly => "rows only — several bodies and no Output".to_string(),
            State::NeedsNewerBuild(what) => format!("needs a newer build — {what}"),
            State::DoesNotOpen(why) => format!("does not open — {why}"),
        }
    }
}

/// Everything one scan found.
#[derive(Clone, Debug, Default)]
pub(crate) struct Library {
    /// Every entry that is listed, bundled ones a user entry hides left out. In menu order:
    /// ungrouped by name, then each group by name, bundled groups before the person's own.
    pub(crate) entries: Vec<Entry>,
    /// The folders that were read, for a listing that has to say where to put a file.
    pub(crate) folders: Vec<(Origin, PathBuf)>,
}

/// Whether a file is a document by its name: `.fform`, or `.fieldform` from before the rename.
fn is_document(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| crate::file_names::DOCUMENT_EXTENSIONS.iter().any(|d| e.eq_ignore_ascii_case(d)))
}

fn is_hidden(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.'))
}

/// The documents directly in `folder`, and one subfolder down as a group. Deeper folders, hidden
/// files and anything that is not a document are not read. Sorted, so a scan lists the same
/// folder the same way on every machine.
fn files_in(folder: &Path) -> Vec<(Option<String>, PathBuf)> {
    let mut found = Vec::new();
    let Ok(read) = std::fs::read_dir(folder) else { return found };
    let mut paths: Vec<PathBuf> = read.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if is_hidden(&path) {
            continue;
        }
        if path.is_dir() {
            let Some(group) = path.file_name().and_then(|n| n.to_str()).map(str::to_string) else {
                continue;
            };
            let Ok(inner) = std::fs::read_dir(&path) else { continue };
            let mut inner: Vec<PathBuf> = inner.filter_map(|e| e.ok()).map(|e| e.path()).collect();
            inner.sort();
            for file in inner {
                if file.is_file() && !is_hidden(&file) && is_document(&file) {
                    found.push((Some(group.clone()), file));
                }
            }
        } else if path.is_file() && is_document(&path) {
            found.push((None, path));
        }
    }
    found
}

/// Reads one file as a definition, and says what state that leaves it in.
pub(crate) fn read_entry(path: &Path) -> (State, Option<Definition>) {
    let doc = match fieldform_io::open(path) {
        Ok((doc, _archive)) => doc,
        Err(fieldform_io::FormatError::UnsupportedVersion { found_major, found_minor }) => {
            let what = format!("it was written in format {found_major}.{found_minor}, which this build cannot read");
            return (State::NeedsNewerBuild(what), None);
        }
        Err(e) => return (State::DoesNotOpen(e.to_string()), None),
    };
    match Definition::of(doc) {
        Ok(def) => {
            let state = if def.output.is_some() { State::Ready } else { State::RowsOnly };
            (state, Some(def))
        }
        Err(Unreadable::NeedsNewerBuild(kind)) => {
            (State::NeedsNewerBuild(format!("it uses a block this one does not know (`{kind}`)")), None)
        }
        Err(Unreadable::DoesNotOpen(why)) => (State::DoesNotOpen(why), None),
    }
}

impl Library {
    /// Reads every folder in `folders`, bundled ones first.
    pub(crate) fn scan(folders: &[(Origin, PathBuf)]) -> Library {
        let mut entries: Vec<Entry> = Vec::new();
        for (origin, folder) in folders {
            for (group, path) in files_in(folder) {
                let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
                let (state, definition) = read_entry(&path);
                entries.push(Entry { group, name, origin: *origin, path, state, definition, hides_bundled: false });
            }
        }
        // A person's entry hides the bundled one of the same group and name, and says so.
        let keys_of = |origin: Origin, entries: &[Entry]| -> Vec<String> {
            entries.iter().filter(|e| e.origin == origin).map(|e| e.key().to_lowercase()).collect()
        };
        let user_keys = keys_of(Origin::User, &entries);
        let bundled_keys = keys_of(Origin::Bundled, &entries);
        entries.retain(|e| e.origin == Origin::User || !user_keys.contains(&e.key().to_lowercase()));
        for e in entries.iter_mut().filter(|e| e.origin == Origin::User) {
            e.hides_bundled = bundled_keys.contains(&e.key().to_lowercase());
        }
        // A group is the bundled one's wherever a bundled file is in it.
        let bundled_groups: Vec<String> = entries
            .iter()
            .filter(|e| e.origin == Origin::Bundled)
            .filter_map(|e| e.group.clone())
            .collect();
        entries.sort_by_key(|e| {
            let rank = match &e.group {
                None => 0,
                Some(g) if bundled_groups.contains(g) => 1,
                Some(_) => 2,
            };
            (rank, e.group.clone().map(|g| g.to_lowercase()), e.name.to_lowercase())
        });
        Library { entries, folders: folders.to_vec() }
    }

    /// The entry `key` names: `Group/Name` or a bare `Name`, ignoring case. A bare name two groups
    /// share is refused with both.
    pub(crate) fn find(&self, key: &str) -> Result<&Entry, String> {
        let key = key.trim();
        if let Some(e) = self.entries.iter().find(|e| e.key().eq_ignore_ascii_case(key)) {
            return Ok(e);
        }
        let bare: Vec<&Entry> = self.entries.iter().filter(|e| e.name.eq_ignore_ascii_case(key)).collect();
        match bare.as_slice() {
            [one] => Ok(one),
            [] => Err(format!("No extension is called {key:?}{}", self.offered())),
            many => {
                let keys: Vec<String> = many.iter().map(|e| format!("\"{}\"", e.key())).collect();
                Err(format!("{key:?} is in more than one group — say which: {}", keys.join(", ")))
            }
        }
    }

    /// ` — the library holds: …`, or that it holds nothing.
    fn offered(&self) -> String {
        if self.entries.is_empty() {
            " — no extensions are installed".to_string()
        } else {
            let keys: Vec<String> = self.entries.iter().map(Entry::key).collect();
            format!(" — the library holds {}", keys.join(", "))
        }
    }

    /// The groups in menu order, each with its entries; `None` first for the ungrouped ones.
    pub(crate) fn groups(&self) -> Vec<(Option<&str>, Vec<&Entry>)> {
        let mut out: Vec<(Option<&str>, Vec<&Entry>)> = Vec::new();
        for e in &self.entries {
            let group = e.group.as_deref();
            match out.last_mut() {
                Some((g, list)) if *g == group => list.push(e),
                _ => out.push((group, vec![e])),
            }
        }
        out
    }

    /// What `extensions` prints: each entry's group, name and state, with its inputs, their
    /// types and defaults.
    pub(crate) fn listing(&self) -> String {
        let folders: Vec<String> = self
            .folders
            .iter()
            .map(|(o, f)| format!("{}: {}", if *o == Origin::Bundled { "bundled" } else { "yours" }, f.display()))
            .collect();
        if self.entries.is_empty() {
            return format!("No extensions installed. Folders read — {}", folders.join("; "));
        }
        let mut lines = vec![format!("{} extension{}:", self.entries.len(), if self.entries.len() == 1 { "" } else { "s" })];
        for e in &self.entries {
            let mut line = format!("  {} — {}", e.label(), e.state_words());
            if e.hides_bundled {
                line.push_str(" (hides the bundled one)");
            }
            match &e.definition {
                Some(def) => line.push_str(&format!("; {}", inputs_words(def))),
                // Where it is, so the file that will not insert can be found and mended.
                None => line.push_str(&format!(" ({})", e.path.display())),
            }
            lines.push(line);
        }
        lines.push(format!("Folders read — {}", folders.join("; ")));
        lines.join("\n")
    }
}

/// `inputs: radius (number, 20), Target (body)`, or that there are none.
pub(crate) fn inputs_words(def: &Definition) -> String {
    use super::definition::InputKind;
    if def.inputs.is_empty() {
        return "no inputs".to_string();
    }
    let listed: Vec<String> = def
        .inputs
        .iter()
        .map(|i| match &i.kind {
            InputKind::Number { default } => format!("{} (number, {})", i.name, trim_number(*default)),
            InputKind::Body => format!("{} (body)", i.name),
        })
        .collect();
    format!("inputs: {}", listed.join(", "))
}

/// A default as a person would type it: `20`, not `20.0`.
fn trim_number(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// The person's folder: `extensions` beside their settings file, made on first use.
///
/// **Under test, a folder of the test process's own** in the temporary directory, so a test never
/// reads or writes whatever a developer keeps in theirs, and `saveextension` still has somewhere
/// to write.
pub(crate) fn user_folder() -> Option<PathBuf> {
    if cfg!(test) {
        return Some(std::env::temp_dir().join(format!("fieldform-extensions-test-{}", std::process::id())));
    }
    Some(crate::display_quality::settings_path()?.with_file_name("extensions"))
}

/// The bundled folder: `extensions` beside the executable, shipped with the build.
///
/// **And, in a debug build only, the source tree's copy** when there is none beside the
/// executable, so a `cargo run` and the tests see the bundled groups without a copy step. A
/// release build has no such fallback and no path compiled into it.
pub(crate) fn bundled_folder() -> Option<PathBuf> {
    let beside = std::env::current_exe().ok()?.parent()?.join("extensions");
    if beside.is_dir() {
        return Some(beside);
    }
    #[cfg(debug_assertions)]
    {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("extensions");
        if source.is_dir() {
            return Some(source);
        }
    }
    None
}

/// The folders a scan reads, bundled first.
pub(crate) fn folders() -> Vec<(Origin, PathBuf)> {
    let mut out = Vec::new();
    if let Some(b) = bundled_folder() {
        out.push((Origin::Bundled, b));
    }
    if let Some(u) = user_folder() {
        out.push((Origin::User, u));
    }
    out
}

/// Whether `word` can be an entry's or a group's file name on every system the application
/// runs on: something in it, no separator, no character a file name may not hold, not hidden.
pub(crate) fn valid_file_word(word: &str) -> Result<(), String> {
    let trimmed = word.trim();
    if trimmed.is_empty() {
        return Err("a name needs something in it".to_string());
    }
    if trimmed != word {
        return Err(format!("{word:?} starts or ends with a space"));
    }
    if word.starts_with('.') {
        return Err(format!("{word:?} starts with a dot, which hides a file"));
    }
    if let Some(c) = word.chars().find(|c| matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control()) {
        return Err(format!("{word:?} has {c:?} in it, which a file name cannot hold"));
    }
    Ok(())
}

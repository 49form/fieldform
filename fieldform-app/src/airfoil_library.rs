// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! The sections an airfoil's Shape list offers: the ones built into the application and the
//! person's own files (the airfoil block spec §5.3, §5.4).
//!
//! **A list of shapes to copy from, and nothing a document depends on.** Choosing a section
//! copies its points into the document, with no path and no link back here, so a document never
//! changes because this list did: a file deleted from the folder, or a section dropped from a
//! later build, leaves every airfoil that was made from it exactly as it was. That is the
//! extensions' own rule.
//!
//! **Three kinds of entry, one path for two of them.** A NACA shortcut fills in four digits, and
//! the section is worked out from its formula. A bundled section and a person's file are both
//! coordinate files, read by the same reader and fitted by the same fit
//! (`fieldform_scene::airfoil::read_coordinates`); they differ only in where the text comes from
//! and in a bundled one naming the report it was transcribed from.

use crate::*;
use fieldform_scene::airfoil::read_coordinates;
use fieldform_scene::{Airfoil, AirfoilShape, Frame};
use std::path::{Path, PathBuf};

/// The group a person's own files are listed under.
pub(crate) const YOURS: &str = "Yours";

/// The group the four-digit shortcuts are listed under.
pub(crate) const NACA: &str = "NACA";

/// The groups, in the order the list shows them (§5.3).
pub(crate) const GROUPS: &[&str] = &[NACA, "General aviation", "Laminar flow", "Supercritical", YOURS];

/// The four-digit sections offered as shortcuts, each of which fills in the digits (§5.3).
pub(crate) const NACA_SHORTCUTS: &[&str] = &["0006", "0009", "0012", "0015", "0018", "2412", "2415", "4412", "4415", "6409"];

/// How many points a side an entry's small drawing is made of.
const OUTLINE_A_SIDE: usize = 20;

/// The sections built into the application: the group each is listed under, its file's name, and
/// the file's text.
///
/// **One `.dat` a section, in `fieldform-app/airfoils/<group>/`**, each opening with `#` lines
/// that give the report it was transcribed from, the table in that report, and the terms the
/// report is published on (§5.3). `every_library_section_reads_and_is_as_thick_as_its_name`
/// holds each of them to that, to its own name's thickness, and to an outline that does not
/// cross itself. `NOTICE` lists the reports.
pub(crate) const BUNDLED: &[(&str, &str, &str)] = &[
    ("General aviation", "ls1-0413.dat", include_str!("../airfoils/general-aviation/ls1-0413.dat")),
    ("General aviation", "ls1-0413-mod.dat", include_str!("../airfoils/general-aviation/ls1-0413-mod.dat")),
    ("General aviation", "ms1-0313.dat", include_str!("../airfoils/general-aviation/ms1-0313.dat")),
    ("General aviation", "ms1-0317.dat", include_str!("../airfoils/general-aviation/ms1-0317.dat")),
    ("Laminar flow", "nlf1-0215f.dat", include_str!("../airfoils/laminar-flow/nlf1-0215f.dat")),
    ("Laminar flow", "nlf1-0416.dat", include_str!("../airfoils/laminar-flow/nlf1-0416.dat")),
    ("Supercritical", "sc2-0402.dat", include_str!("../airfoils/supercritical/sc2-0402.dat")),
    ("Supercritical", "sc2-0403.dat", include_str!("../airfoils/supercritical/sc2-0403.dat")),
    ("Supercritical", "sc2-0503.dat", include_str!("../airfoils/supercritical/sc2-0503.dat")),
    ("Supercritical", "sc2-0404.dat", include_str!("../airfoils/supercritical/sc2-0404.dat")),
    ("Supercritical", "sc2-0406.dat", include_str!("../airfoils/supercritical/sc2-0406.dat")),
    ("Supercritical", "sc2-0606.dat", include_str!("../airfoils/supercritical/sc2-0606.dat")),
    ("Supercritical", "sc2-0706.dat", include_str!("../airfoils/supercritical/sc2-0706.dat")),
    ("Supercritical", "sc2-1006.dat", include_str!("../airfoils/supercritical/sc2-1006.dat")),
    ("Supercritical", "sc2-0010.dat", include_str!("../airfoils/supercritical/sc2-0010.dat")),
    ("Supercritical", "sc2-0410.dat", include_str!("../airfoils/supercritical/sc2-0410.dat")),
    ("Supercritical", "sc2-0610.dat", include_str!("../airfoils/supercritical/sc2-0610.dat")),
    ("Supercritical", "sc2-0710.dat", include_str!("../airfoils/supercritical/sc2-0710.dat")),
    ("Supercritical", "sc2-1010.dat", include_str!("../airfoils/supercritical/sc2-1010.dat")),
    ("Supercritical", "sc2-0012.dat", include_str!("../airfoils/supercritical/sc2-0012.dat")),
    ("Supercritical", "sc2-0412.dat", include_str!("../airfoils/supercritical/sc2-0412.dat")),
    ("Supercritical", "sc2-0612.dat", include_str!("../airfoils/supercritical/sc2-0612.dat")),
    ("Supercritical", "sc2-0712.dat", include_str!("../airfoils/supercritical/sc2-0712.dat")),
    ("Supercritical", "sc2-0414.dat", include_str!("../airfoils/supercritical/sc2-0414.dat")),
    ("Supercritical", "sc2-0614.dat", include_str!("../airfoils/supercritical/sc2-0614.dat")),
    ("Supercritical", "sc2-0714.dat", include_str!("../airfoils/supercritical/sc2-0714.dat")),
    ("Supercritical", "sc2-0518.dat", include_str!("../airfoils/supercritical/sc2-0518.dat")),
];

/// One line of the Shape list.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Entry {
    /// The group it is listed under: one of [`GROUPS`].
    pub(crate) group: &'static str,
    /// What the list calls it, and what `airfoil library=` reads.
    pub(crate) name: String,
    /// The shape an airfoil takes from it, every number of it a literal.
    pub(crate) shape: AirfoilShape,
    /// Its outline in fractions of the chord, for the small drawing beside its name: from the
    /// tail over the top, round the nose and back.
    pub(crate) outline: Vec<[f64; 2]>,
    /// Where it is from: its formula, its report and that report's terms, or its file.
    pub(crate) from: String,
}

/// A number that is typed, and nothing for one a variable drives: a section in the list is
/// outside any document, so it has no variables to read.
pub(crate) fn literal(number: &ParamRef) -> Option<f64> {
    match number {
        ParamRef::Literal(value) => Some(*value),
        _ => None,
    }
}

/// A shape's outline in fractions of the chord, or nothing where its numbers draw none.
pub(crate) fn outline_of(shape: &AirfoilShape) -> Vec<[f64; 2]> {
    let airfoil = Airfoil {
        shape: shape.clone(),
        chord: ParamRef::Literal(1.0),
        ..crate::airfoil_block::default_airfoil(Frame::default())
    };
    airfoil
        .values(&literal)
        .and_then(|values| values.section())
        .map(|section| section.outline(OUTLINE_A_SIDE))
        .unwrap_or_default()
}

/// A bundled file as an entry, or why it is not one.
///
/// **Its report, its table and its terms are required**, since a section with no source is one
/// nobody can check and one with no terms is one this project may not ship.
pub(crate) fn bundled_entry(group: &'static str, file: &str, text: &str) -> Result<Entry, String> {
    let read = read_coordinates(text).map_err(|why| format!("{file}: {why}"))?;
    let said = |key: &str| read.said(key).map(str::to_string).ok_or_else(|| format!("{file}: it has no `# {key}:` line"));
    let (report, table, terms) = (said("report")?, said("table")?, said("terms")?);
    let name = read.title.clone().ok_or_else(|| format!("{file}: it has no title"))?;
    let source = format!("{report}, table {table}");
    let from = format!("{source}. {terms}");
    let shape = AirfoilShape::from_coordinates(read, &name, Some(source));
    Ok(Entry { group, name, outline: outline_of(&shape), shape, from })
}

/// The entries that are the same in every session: the shortcuts, then the bundled sections in
/// the order of their groups. Worked out once.
fn built_in() -> &'static [Entry] {
    static BUILT_IN: std::sync::OnceLock<Vec<Entry>> = std::sync::OnceLock::new();
    BUILT_IN.get_or_init(|| {
        let mut entries: Vec<Entry> = NACA_SHORTCUTS
            .iter()
            .filter_map(|digits| {
                let shape = AirfoilShape::from_digits(digits)?;
                Some(Entry {
                    group: NACA,
                    name: format!("NACA {digits}"),
                    outline: outline_of(&shape),
                    shape,
                    from: "Worked out from its formula (NASA TM-4741)".to_string(),
                })
            })
            .collect();
        // A bundled file that does not read is a fault of the build, which its test reports by
        // name; here it is left out rather than taking the list down with it.
        let mut bundled: Vec<Entry> =
            BUNDLED.iter().filter_map(|(group, file, text)| bundled_entry(group, file, text).ok()).collect::<Vec<Entry>>();
        bundled.sort_by_key(|entry| GROUPS.iter().position(|group| *group == entry.group));
        entries.extend(bundled);
        entries
    })
}

/// Whether a shape is one of the sections built into the application, by its name and to the
/// point: one that `airfoil library=` draws on any machine, at any thickness.
pub(crate) fn is_built_in(shape: &AirfoilShape) -> bool {
    built_in().iter().any(|entry| entry.shape.same_section(shape))
}

/// The person's folder: `airfoils`, beside their `extensions` folder (§5.4).
///
/// **Under test, a folder of the test process's own** in the temporary directory, so a test never
/// reads or writes whatever a developer keeps in theirs. A test that writes to it gives its `App`
/// a folder of its own instead (`CurveState::airfoil_folder`), since tests of one process run
/// side by side.
pub(crate) fn user_folder() -> Option<PathBuf> {
    if cfg!(test) {
        return Some(std::env::temp_dir().join(format!("fieldform-airfoils-test-{}", std::process::id())));
    }
    Some(crate::display_quality::settings_path()?.with_file_name("airfoils"))
}

/// Whether a file is named as a coordinate file is: `.dat` or `.txt`.
pub(crate) fn is_coordinate_file(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("dat") || extension.eq_ignore_ascii_case("txt"))
}

/// A file's name without its folder or its ending: what a section with no title is called.
fn stem_of(path: &Path) -> String {
    path.file_stem().map(|stem| stem.to_string_lossy().into_owned()).filter(|stem| !stem.is_empty()).unwrap_or_else(|| "Section".to_string())
}

/// A coordinate file's bytes as a shape: called by its title, or by `otherwise` where it has
/// none. Why not, where it is no section.
///
/// Read as text whatever its bytes: a title in an old encoding loses its odd letters and the
/// numbers under it are still numbers.
pub(crate) fn shape_from_bytes(bytes: &[u8], otherwise: &str) -> Result<AirfoilShape, String> {
    let read = read_coordinates(&String::from_utf8_lossy(bytes))?;
    Ok(AirfoilShape::from_coordinates(read, otherwise, None))
}

/// A person's file as an entry, or why it is not a section.
pub(crate) fn file_entry(path: &Path) -> Result<Entry, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let shape = shape_from_bytes(&bytes, &stem_of(path))?;
    Ok(Entry { group: YOURS, name: shape.name(&literal), outline: outline_of(&shape), shape, from: path.display().to_string() })
}

/// Puts a file's contents into `folder` under `name`, and answers where they are (§5.4).
///
/// **A file that is there is never written over.** Where `name` is taken by the same contents,
/// that file is the answer and nothing is written; where it is taken by other contents, the
/// lowest free `name 2`, `name 3` is used, or the first of those that already holds the same
/// contents.
pub(crate) fn keep(folder: &Path, name: &str, contents: &[u8]) -> Result<PathBuf, String> {
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let given = Path::new(name);
    let stem = stem_of(given);
    let ending = given.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_else(|| "dat".to_string());
    for n in 1..10_000 {
        let file = if n == 1 { format!("{stem}.{ending}") } else { format!("{stem} {n}.{ending}") };
        let path = folder.join(file);
        match std::fs::read(&path) {
            Ok(there) if there == contents => return Ok(path),
            Ok(_) => continue,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                use std::io::Write;
                // `create_new`: made only if it is still not there, so a file that appeared
                // since the read above is not written over either.
                let mut made = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                made.write_all(contents).map_err(|e| format!("{}: {e}", path.display()))?;
                return Ok(path);
            }
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
    Err(format!("{}: every name from {stem} to {stem} 9999 is taken", folder.display()))
}

/// The sections the Shape list offers, as last read.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct AirfoilLibrary {
    /// Every entry: the built-in ones in the order of their groups, then the person's own by
    /// file name.
    pub(crate) entries: Vec<Entry>,
    /// The files in the person's folder that are no section: each file's name, and why.
    pub(crate) unread: Vec<(String, String)>,
}

impl AirfoilLibrary {
    /// The built-in sections and whatever coordinate files `folder` holds. A folder that is not
    /// there holds none, and is not made: it is made when something is first kept in it.
    pub(crate) fn load(folder: Option<&Path>) -> Self {
        let mut library = AirfoilLibrary { entries: built_in().to_vec(), unread: Vec::new() };
        let Some(folder) = folder else { return library };
        let mut files: Vec<PathBuf> = std::fs::read_dir(folder)
            .into_iter()
            .flatten()
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.is_file() && is_coordinate_file(path))
            .collect();
        files.sort_by_key(|path| path.file_name().map(|name| name.to_string_lossy().to_lowercase()));
        for path in files {
            match file_entry(&path) {
                Ok(entry) => library.entries.push(entry),
                Err(why) => {
                    let name = path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
                    library.unread.push((name, why));
                }
            }
        }
        library
    }

    /// The entry called `name`, case aside. A built-in section wins a name a file also has.
    pub(crate) fn find(&self, name: &str) -> Option<&Entry> {
        let wanted = name.trim();
        self.entries.iter().find(|entry| entry.name.eq_ignore_ascii_case(wanted))
    }

    /// The entries of one group whose names hold `filter`, case aside, in the list's order.
    pub(crate) fn offered<'a>(&'a self, group: &'a str, filter: &'a str) -> impl Iterator<Item = &'a Entry> + 'a {
        let wanted = filter.trim().to_lowercase();
        self.entries
            .iter()
            .filter(move |entry| entry.group == group && (wanted.is_empty() || entry.name.to_lowercase().contains(&wanted)))
    }
}

/// A path as a console line writes it: with forward slashes, which every system reads and no
/// quoting disturbs.
pub(crate) fn slashed(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

impl App {
    /// The folder the person's own sections are kept in, if there is anywhere to keep them.
    pub(crate) fn airfoil_folder(&self) -> Option<PathBuf> {
        self.curve_ui.airfoil_folder.clone().or_else(user_folder)
    }

    /// The sections the Shape list offers: read on first use, and again after anything that may
    /// have changed the person's folder.
    pub(crate) fn airfoil_sections(&mut self) -> &AirfoilLibrary {
        if self.curve_ui.airfoil_library.is_none() {
            let folder = self.airfoil_folder();
            self.curve_ui.airfoil_library = Some(AirfoilLibrary::load(folder.as_deref()));
        }
        self.curve_ui.airfoil_library.as_ref().expect("read above")
    }

    /// `airfoil -sections`: reads the person's folder again and says what the Shape list offers,
    /// a group a line, and which files of the folder are no section.
    pub(crate) fn list_airfoil_sections(&mut self) {
        self.curve_ui.airfoil_library = None;
        let library = self.airfoil_sections().clone();
        for group in GROUPS {
            let names: Vec<&str> = library.offered(group, "").map(|entry| entry.name.as_str()).collect();
            if !names.is_empty() {
                self.say(format!("{group}: {}", names.join(", ")));
            }
        }
        for (file, why) in &library.unread {
            self.warn(format!("{file} in your airfoils folder is not a section: {why}"));
        }
    }

    /// The shape `airfoil library=<name>` names: a line of the Shape list, whichever group it is
    /// in.
    pub(crate) fn airfoil_shape_from_library(&mut self, name: &str) -> Result<AirfoilShape, String> {
        let library = self.airfoil_sections();
        if let Some(entry) = library.find(name) {
            return Ok(entry.shape.clone());
        }
        let wanted = name.trim().to_lowercase();
        let near: Vec<&str> = library
            .entries
            .iter()
            .filter(|entry| !wanted.is_empty() && entry.name.to_lowercase().contains(&wanted))
            .map(|entry| entry.name.as_str())
            .take(8)
            .collect();
        Err(if near.is_empty() {
            format!("No section in the library is called {} \u{2014} `airfoil -sections` lists them", crate::echo::quoted(name.trim()))
        } else {
            format!("No section in the library is called {}: there is {}", crate::echo::quoted(name.trim()), near.join(", "))
        })
    }

    /// The shape `airfoil file=<path>` reads. The file is used and not added to the list (§5.4).
    ///
    /// **A bare name that is no file where the application stands is looked for among the
    /// person's own**, so `file="my-section.dat"` finds what an import kept. An agent's path has
    /// been made whole inside its own folders before it reaches here, and is read as given.
    pub(crate) fn airfoil_shape_from_file(&self, given: &str) -> Result<AirfoilShape, String> {
        let given = given.trim();
        if given.is_empty() {
            return Err("`airfoil file=` takes the path of a coordinate file: a .dat or a .txt".to_string());
        }
        let mut path = PathBuf::from(given);
        if !path.is_file()
            && path.components().count() == 1
            && let Some(kept) = self.airfoil_folder().map(|folder| folder.join(given)).filter(|kept| kept.is_file())
        {
            path = kept;
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("`airfoil file=` could not read {}: {e}", path.display()))?;
        shape_from_bytes(&bytes, &stem_of(&path)).map_err(|why| format!("{} is not a section: {why}", path.display()))
    }

    /// *Import airfoil...*: asks for coordinate files, several at once, and hands them to
    /// [`Self::import_airfoils`].
    pub(crate) fn import_airfoils_dialog(&mut self, into: fieldform_scene::AirfoilId) {
        if !self.may_open_a_dialog("Import airfoil", "airfoil file=<path>") {
            return;
        }
        // Both cases of each ending: a Linux file chooser matches a filter exactly.
        let dialog = rfd::FileDialog::new().set_title("Import airfoil").add_filter("Airfoil coordinates", &["dat", "txt", "DAT", "TXT"]);
        self.ask_for_paths(dialog, move |app, paths| app.import_airfoils(into, paths));
    }

    /// Takes coordinate files into the person's folder, and makes the first good one the shape
    /// of `into` (§5.4).
    ///
    /// **Each file stands or falls alone.** One that is no section is named with the reason and
    /// the rest go in. Each good one is copied into the folder, never over a file that is there
    /// ([`keep`]), and is in the list from then on. **The shape is one undo step and the copy is
    /// none**: undo gives the block its old shape back and the file stays listed, since a file
    /// that came and went with the history would be one the person could not count on. Where the
    /// copy cannot be written the shape is still taken, from the file where it is, and the
    /// message says that it was not kept.
    pub(crate) fn import_airfoils(&mut self, into: fieldform_scene::AirfoilId, paths: Vec<PathBuf>) {
        let folder = self.airfoil_folder();
        let mut first: Option<PathBuf> = None;
        let (mut kept, mut loose, mut bad): (Vec<String>, Vec<(String, String, bool)>, Vec<(String, String)>) = Default::default();
        for path in &paths {
            let file = path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_else(|| slashed(path));
            let bytes = match std::fs::read(path) {
                Ok(bytes) => bytes,
                Err(e) => {
                    bad.push((file, e.to_string()));
                    continue;
                }
            };
            if let Err(why) = shape_from_bytes(&bytes, &stem_of(path)) {
                bad.push((file, why));
                continue;
            }
            let copy = match &folder {
                Some(folder) => keep(folder, &file, &bytes),
                None => Err("no settings folder could be found".to_string()),
            };
            match copy {
                Ok(copy) => {
                    first.get_or_insert(copy);
                    kept.push(file);
                }
                Err(why) => {
                    // The first good file is the one the block takes, kept or not.
                    loose.push((file, why, first.is_none()));
                    first.get_or_insert_with(|| path.clone());
                }
            }
        }
        self.curve_ui.airfoil_library = None;
        for (file, why) in &bad {
            self.warn(format!("{file} was not imported: {why}"));
        }
        for (file, why, used) in &loose {
            self.warn(if *used {
                format!("{file} is used here and was not kept in your airfoils folder, so it is not in the list: {why}")
            } else {
                format!("{file} was not kept in your airfoils folder: {why}")
            });
        }
        if !kept.is_empty() {
            self.say(format!("Imported into Yours: {}", kept.join(", ")));
        }
        if let Some(path) = first {
            let label = self.airfoil_label(into);
            self.airfoil_line(format!("airfoil block={} file={}", crate::echo::quoted(&label), crate::echo::quoted(&slashed(&path))));
        }
    }
}

/// The text of a small section's file, for tests: a round nose and a closed tail, `lift` high
/// over the chord and half as deep under it, at 12 stations a side and so 25 points. A title of
/// no letters leaves the title line out.
#[cfg(test)]
pub(crate) fn test_section_file(title: &str, lift: f64) -> String {
    let stations = 12;
    let x = |i: usize| 0.5 * (1.0 - (std::f64::consts::PI * i as f64 / stations as f64).cos());
    // Nought at both ends, and round at the nose as a square root is.
    let height = |x: f64| x.sqrt() * (1.0 - x) / 0.3849;
    let mut text = if title.is_empty() { String::new() } else { format!("{title}\n") };
    for i in (0..=stations).rev() {
        text.push_str(&format!("{:.5} {:.5}\n", x(i), lift * height(x(i))));
    }
    for i in 1..=stations {
        text.push_str(&format!("{:.5} {:.5}\n", x(i), -0.5 * lift * height(x(i))));
    }
    text
}

/// The points of a section that stand off their neighbours by more than its rounding allows:
/// each one's place in the loop, how far off it is, and how far it may be. What finds a digit
/// read wrongly from a scanned table (the airfoil block spec §5.3, *Getting the digits right*).
/// The points are on a chord of one, as a report prints them.
///
/// **Each point is held against the cubic through its four nearest neighbours on its own
/// side**, with the heights taken against the square root of the distance from the nose: a
/// section's height is smooth in that, where against the distance itself it is not at the nose.
/// It does not matter then how unevenly a table's stations are spaced, which it does where the
/// outline is measured from point to point.
///
/// **What it may be off by is worked out from the neighbours alone, so a wrong height cannot
/// excuse itself.** A height printed to a digit is within half of it of the truth, and the cubic
/// adds its four neighbours' errors by its weights. To that is added what a cubic misses of the
/// curve itself, taken as the difference between two cubics through different neighbours,
/// neither of which reads the point in question.
///
/// **The two stations beside the nose are allowed [`BESIDE_THE_NOSE`] more.** A cambered
/// section's foremost point is not quite where its table has zero, so there a side's height is
/// not the smooth thing the cubic takes it for, and the two cubics differ by more at the station
/// after those as well. A wrong digit in the third place is found everywhere else; at the three
/// stations nearest the nose, and for one unit in the last place anywhere, it is the second
/// reading of the page that finds it.
#[cfg(test)]
pub(crate) fn stand_offs(points: &[[f64; 2]], half_digit: f64) -> Vec<(usize, f64, f64)> {
    let nose = (0..points.len()).min_by(|a, b| points[*a][0].total_cmp(&points[*b][0])).unwrap_or(0);
    let mut found = Vec::new();
    // Each side as places in the loop, from the nose to the tail.
    let sides: [Vec<usize>; 2] = [(0..=nose).rev().collect(), (nose..points.len()).collect()];
    for side in sides {
        if side.len() < 6 {
            continue;
        }
        let along = |i: usize| (points[side[i]][0] - points[nose][0]).max(0.0).sqrt();
        // The cubic through four places of the side, read at place `i`, and the sum of its
        // weights' sizes: how much of its neighbours' rounding it can add up.
        let cubic = |i: usize, through: [usize; 4]| -> (f64, f64) {
            through.iter().fold((0.0, 0.0), |(height, weights), j| {
                let weight: f64 =
                    through.iter().filter(|k| *k != j).map(|k| (along(i) - along(*k)) / (along(*j) - along(*k))).product();
                (height + weight * points[side[*j]][1], weights + weight.abs())
            })
        };
        // The nose itself is where the distances are measured from, so it is not asked about.
        for i in 1..side.len() {
            let mut nearest: Vec<usize> = (0..side.len()).filter(|j| *j != i).collect();
            nearest.sort_by_key(|j| (j.abs_diff(i), *j));
            let (first, weights) = cubic(i, [nearest[0], nearest[1], nearest[2], nearest[3]]);
            // The other cubics through four of its five nearest: each leaves one of the first
            // four out for the fifth. Where the five lie on one cubic they all agree.
            let others = (0..4).map(|out| {
                let mut through = [nearest[0], nearest[1], nearest[2], nearest[3]];
                through[out] = nearest[4];
                (cubic(i, through).0 - first).abs()
            });
            let apart = others.fold(0.0, f64::max);
            // Two points of a side at one station, which no cubic passes through.
            if !(first.is_finite() && apart.is_finite()) {
                continue;
            }
            let miss = (points[side[i]][1] - first).abs();
            let beside_the_nose = if i <= 2 { BESIDE_THE_NOSE } else { 0.0 };
            let may = (1.0 + weights) * half_digit + apart + beside_the_nose;
            if miss > may {
                found.push((side[i], miss, may));
            }
        }
    }
    found
}

/// What the two stations beside a section's nose may stand off by besides their rounding, in
/// chords ([`stand_offs`]).
#[cfg(test)]
const BESIDE_THE_NOSE: f64 = 1.0e-3;

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of this test's own, emptied first and removed after.
    struct Folder(PathBuf);

    impl Folder {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!("fieldform-airfoil-library-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("a folder in the temporary directory");
            Folder(path)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    use super::test_section_file as lens_file;

    /// **The list opens with the ten four-digit shortcuts, each of which is its digits** (§5.3):
    /// a shape from the formula, called `NACA dddd`, with an outline to draw beside its name.
    #[test]
    fn the_shortcuts_fill_in_the_digits() {
        let library = AirfoilLibrary::load(None);
        let naca: Vec<&Entry> = library.offered(NACA, "").collect();
        assert_eq!(naca.len(), 10);
        for (entry, digits) in naca.iter().zip(NACA_SHORTCUTS) {
            assert_eq!(entry.name, format!("NACA {digits}"));
            assert_eq!(Some(&entry.shape), AirfoilShape::from_digits(digits).as_ref());
            assert_eq!(entry.outline.len(), 2 * OUTLINE_A_SIDE - 1, "{}: tail, nose and tail", entry.name);
            let (first, last) = (entry.outline[0], entry.outline[entry.outline.len() - 1]);
            assert!((first[0] - 1.0).abs() < 1e-3 && (last[0] - 1.0).abs() < 1e-3, "{}: from the tail and back to it", entry.name);
            assert!(entry.outline[OUTLINE_A_SIDE - 1][0].abs() < 1e-9, "{}: round the nose", entry.name);
        }
        assert_eq!(library.find("naca 6409").map(|e| e.name.as_str()), Some("NACA 6409"), "found whatever its case");
        assert_eq!(library.offered(NACA, "44").count(), 2, "the filter narrows a group");
        assert!(library.find("NACA 9999").is_none());
    }

    /// The points of the bundled sections that [`stand_offs`] finds, each read a third time on
    /// the page image, large, and found to be what the table prints: the file, and the point.
    ///
    /// They are all in the four tables printed to five and six places at thirty to forty-five
    /// stations a side, where a cubic through stations that far apart misses the curve by more
    /// than so fine a rounding allows; none stands off by more than 0.0004 of the chord. The
    /// other twenty-three tables have none.
    const READ_AGAIN: &[(&str, f64, f64)] = &[
        ("ms1-0313.dat", 0.025, 0.03445),
        ("ms1-0313.dat", 0.0375, 0.041872),
        ("ms1-0313.dat", 0.175, 0.070963),
        ("ms1-0317.dat", 0.0125, 0.03099),
        ("ms1-0317.dat", 0.5, 0.09535),
        ("ms1-0317.dat", 0.55, 0.09073),
        ("ms1-0317.dat", 0.8, 0.04687),
        ("ms1-0317.dat", 0.175, -0.06099),
        ("ms1-0317.dat", 0.2, -0.0633),
        ("ms1-0317.dat", 0.525, -0.06389),
        ("nlf1-0215f.dat", 0.81565, 0.00804),
        ("nlf1-0416.dat", 0.57122, -0.04063),
    ];

    /// **Every bundled section reads, is as thick as its name says, does not cross itself, and
    /// names its report and its terms** (§5.3, test 14). The reader refuses an outline that
    /// crosses itself, and `bundled_entry` one with no report, table or terms; the thickness is
    /// held here, to the two digits a section's name ends in.
    #[test]
    fn every_library_section_reads_and_is_as_thick_as_its_name() {
        let mut names = std::collections::HashSet::new();
        for (group, file, text) in BUNDLED {
            assert!(GROUPS.contains(group) && *group != YOURS && *group != NACA, "{file}: {group} is not a group of the library");
            let entry = bundled_entry(group, file, text).unwrap_or_else(|why| panic!("{why}"));
            assert!(names.insert(entry.name.to_lowercase()), "{file}: a second section called {}", entry.name);
            assert!(entry.from.contains("NASA") && entry.from.contains("Public Use Permitted"), "{file}: {}", entry.from);
            let AirfoilShape::Points { points, half_digit, source, .. } = &entry.shape else { panic!("{file}: not coordinates") };
            assert!(source.is_some(), "{file}: its report is kept with it");
            let digits: String = entry.name.chars().rev().skip_while(|c| !c.is_ascii_digit()).take_while(char::is_ascii_digit).collect();
            let named: f64 = digits.chars().rev().collect::<String>().parse::<f64>().expect("a name that ends in digits") % 100.0;
            let fitted = fieldform_scene::airfoil::Fitted::of(points, *half_digit).unwrap_or_else(|why| panic!("{file}: {why}"));
            let thick = fitted.thickest() * 100.0;
            assert!((thick - named).abs() < 0.15, "{file}: {} is {thick:.3} % thick", entry.name);
            // A point that stands off its neighbours is one to read again on the page, and
            // those that were are listed: any other is a digit not yet looked at.
            for (place, by, may) in stand_offs(points, *half_digit) {
                let [x, y] = points[place];
                assert!(
                    READ_AGAIN.contains(&(*file, x, y)),
                    "{file}: the point {x}, {y} stands off its neighbours by {by:.6}, and may by {may:.6}: read it again on the page"
                );
            }
            for (_, x, y) in READ_AGAIN.iter().filter(|(of, ..)| of == file) {
                assert!(points.contains(&[*x, *y]), "{file}: {x}, {y} is listed as read again and is not a point of it");
            }
            assert!(!entry.outline.is_empty(), "{file}: it draws");
        }
    }

    /// **A digit read wrongly stands off its neighbours, and a table read rightly does not**: the
    /// check a transcription is held to. A 2412 at a hundred and three stations and four places,
    /// as a report prints one, has no point further off than its rounding; with one height's
    /// third place changed, that point and no other is found, on either side and at any place
    /// along it.
    #[test]
    fn a_wrong_digit_stands_off_its_neighbours() {
        use fieldform_scene::airfoil::Naca4;
        let section = Naca4 { m: 0.02, p: 0.4, t: 0.12, gap: None };
        let stations = 51;
        let round = |v: f64| (v * 1e4).round() / 1e4;
        // The stations a report's table has: close together at the nose, then every 2 %.
        let x = |i: usize| if i < 10 { [0.0, 0.002, 0.005, 0.0125, 0.025, 0.0375, 0.05, 0.075, 0.1, 0.125][i] } else { 0.15 + (i - 10) as f64 * 0.85 / 41.0 };
        let table = || -> Vec<[f64; 2]> {
            let mut points: Vec<[f64; 2]> = (0..=stations).rev().map(|i| section.point(x(i), true)).collect();
            points.extend((1..=stations).map(|i| section.point(x(i), false)));
            points.into_iter().map(|[x, y]| [round(x), round(y)]).collect()
        };
        let right = table();
        assert_eq!(right.len(), 2 * stations + 1);
        assert_eq!(stand_offs(&right, 0.5e-4), Vec::new(), "a table read rightly");
        // One digit of the third place, 0.0523 read as 0.0533, anywhere but beside the nose; and
        // there, at the three stations each side of it (48 to 50 and 52 to 54), three of them.
        let cases = [4, 17, 30, 44, 47, 55, 56, 58, 70, 88, 99].map(|at| (at, 0.001)).into_iter().chain([48, 49, 50, 52, 53, 54].map(|at| (at, 0.003)));
        for (at, by) in cases {
            let mut wrong = table();
            wrong[at][1] += by;
            let found: Vec<usize> = stand_offs(&wrong, 0.5e-4).into_iter().map(|(at, _, _)| at).collect();
            assert!(found.contains(&at), "the wrong height at {at} is found: {found:?}");
            // Its neighbours' cubics read it, the tail's own from four stations away.
            assert!(found.iter().all(|f| f.abs_diff(at) <= 4), "and nothing far from {at} is blamed: {found:?}");
        }
        // Half of that is found as well where the stations are even.
        let mut slipped = table();
        slipped[30][1] += 0.0005;
        assert!(stand_offs(&slipped, 0.5e-4).iter().any(|(at, _, _)| *at == 30));
    }

    /// **A person's folder is listed under Yours**, by title or by file name, files that are no
    /// section are named with the reason and do not stop the rest, and a built-in section keeps
    /// a name a file also takes.
    #[test]
    fn a_folder_of_files_is_listed_under_yours() {
        let folder = Folder::new("yours");
        std::fs::write(folder.0.join("b-wing.dat"), lens_file("My wing", 0.06)).unwrap();
        std::fs::write(folder.0.join("a-untitled.TXT"), lens_file("", 0.04)).unwrap();
        std::fs::write(folder.0.join("broken.dat"), "Broken\n0 0\n1 x\n").unwrap();
        std::fs::write(folder.0.join("notes.csv"), "not a section").unwrap();
        std::fs::write(folder.0.join("clash.dat"), lens_file("NACA 0012", 0.05)).unwrap();
        let library = AirfoilLibrary::load(Some(&folder.0));
        let yours: Vec<&str> = library.offered(YOURS, "").map(|e| e.name.as_str()).collect();
        assert_eq!(yours, ["a-untitled", "My wing", "NACA 0012"], "by file name, each called by its title or its file");
        assert_eq!(library.unread.len(), 1, "{:?}", library.unread);
        assert_eq!(library.unread[0].0, "broken.dat");
        assert!(library.unread[0].1.contains("line 3"), "{:?}", library.unread);
        let found = library.find("my WING").expect("found by name");
        assert!(matches!(&found.shape, AirfoilShape::Points { source: None, points, .. } if points.len() == 25));
        assert_eq!(library.find("NACA 0012").map(|e| e.group), Some(NACA), "the built-in one wins the name");
        // A folder that is not there holds nothing and is not made by being read.
        let missing = folder.0.join("nowhere");
        assert_eq!(AirfoilLibrary::load(Some(&missing)).offered(YOURS, "").count(), 0);
        assert!(!missing.exists());
    }

    /// **A taken name is never written over** (§5.4): the same contents reuse the file that is
    /// there, and different contents take the lowest free suffix.
    #[test]
    fn keeping_a_file_never_writes_over_one() {
        let folder = Folder::new("keep");
        let inner = folder.0.join("airfoils");
        let first = keep(&inner, "wing.dat", b"one").expect("kept");
        assert_eq!(first, inner.join("wing.dat"), "and the folder is made when something is first kept");
        assert_eq!(keep(&inner, "wing.dat", b"one").expect("kept again"), first, "the same contents are the same file");
        let second = keep(&inner, "wing.dat", b"two").expect("kept beside");
        assert_eq!(second, inner.join("wing 2.dat"));
        assert_eq!(keep(&inner, "wing.dat", b"two").expect("found"), second, "and found again under the suffix");
        assert_eq!(keep(&inner, "wing.dat", b"three").expect("kept"), inner.join("wing 3.dat"));
        assert_eq!(std::fs::read(&first).unwrap(), b"one", "nothing was written over");
        assert_eq!(std::fs::read(&second).unwrap(), b"two");
        assert_eq!(keep(&inner, "plain", b"x").expect("kept"), inner.join("plain.dat"), "a name with no ending is a .dat");
    }
}

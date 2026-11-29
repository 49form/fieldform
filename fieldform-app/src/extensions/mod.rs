// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! Extensions: saved documents that load as blocks.
//!
//! **An extension is data, never code.** It is an ordinary document in an extensions folder; its
//! variables are its inputs, and loading one runs the same reader as opening a document. There
//! is no new file type and nothing in a file that executes.
//!
//! **Inserting embeds.** What an insert makes is ordinary blocks of the host, with fresh ids and
//! nothing that records where they came from, so a document never depends on the folder and never
//! changes because a file in it did.
//!
//! Free of the `App`, so the rules are held by tests: [`library`] reads the folders,
//! [`definition`] reads one document as a definition, and [`insert`] works out the commands
//! that copy one into a host.

pub(crate) mod definition;
pub(crate) mod insert;
pub(crate) mod library;
pub(crate) mod rows;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod bundled_tests;


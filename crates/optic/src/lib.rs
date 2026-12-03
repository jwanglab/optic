//! optic as a library: the BAM/pileup/beta readers, probe maps, federation
//! primitives and CLI types behind the `optic` binary, usable in-process by
//! other tools (e.g. embedding the methylation extractor). The binary in
//! `main.rs` is a thin dispatcher over these modules.

pub mod bam;
pub mod bamio;
pub mod bgzf;
pub mod cli;
pub mod data;
pub mod fed;
pub mod inspect;
pub mod probe;
pub mod sha256;
pub mod warn;

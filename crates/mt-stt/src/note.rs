//! Note file: exclusive header creation, appended blocks, and output path helpers.

use chrono::{DateTime, Local};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Human-readable note title prefix.
pub const NOTE_TITLE_PREFIX: &str = "Reunión";
/// Local timestamp format embedded in the note title.
pub const TITLE_TIMESTAMP_FORMAT: &str = "%Y-%m-%d %H-%M-%S";
/// Number of hex characters in the random note-title suffix.
pub const TITLE_SUFFIX_HEX_LEN: usize = 8;
/// Timestamp format for the header line (`🕒 Inicio: HH:MM`).
pub const HEADER_TIME_FORMAT: &str = "%H:%M";
/// Timestamp format for each block (`**[HH:MM:SS]**`).
pub const BLOCK_TIME_FORMAT: &str = "%H:%M:%S";
/// Full ISO-like timestamp used in `block_saved` events.
pub const ISO_TIMESTAMP_FORMAT: &str = "%Y-%m-%dT%H:%M:%S";
/// Marker line inserted before a block when a speaker change is estimated.
pub const SPEAKER_CHANGE_MARKER: &str = mt_core::SPEAKER_CHANGE_MARKER;

/// Note header lines, exact bytes.
pub fn header_text(started_at: &DateTime<Local>) -> String {
    format!(
        "# 🧠 {NOTE_TITLE_PREFIX}\n\n🕒 Inicio: {}\n\n---\n\n",
        started_at.format(HEADER_TIME_FORMAT)
    )
}

/// Creates the note exclusively and writes the header. Fails if the file exists.
pub fn write_header(path: &Path, started_at: &DateTime<Local>) -> io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(header_text(started_at).as_bytes())
}

/// Formats one block exactly as `**[timestamp]**\n{text}\n\n` with trimmed text.
pub fn block_text(timestamp: &str, text: &str) -> String {
    format!("**[{timestamp}]**\n{}\n\n", text.trim())
}

/// Appends one timestamped block to the note.
pub fn append_text(path: &Path, timestamp: &str, text: &str) -> io::Result<()> {
    let mut file = OpenOptions::new().append(true).open(path)?;
    file.write_all(block_text(timestamp, text).as_bytes())
}

/// Note title: `Reunión - {YYYY-MM-DD HH-MM-SS}-{suffix}.md`.
pub fn note_title(started_at: &DateTime<Local>, suffix: &str) -> String {
    format!(
        "{NOTE_TITLE_PREFIX} - {}-{suffix}.md",
        started_at.format(TITLE_TIMESTAMP_FORMAT)
    )
}

/// Lowercase hex string of exactly [`TITLE_SUFFIX_HEX_LEN`] characters from `entropy`.
pub fn title_suffix(entropy: u64) -> String {
    format!("{entropy:016x}")[..TITLE_SUFFIX_HEX_LEN].to_string()
}

/// Resolves the note path: explicit override, else `obsidian_dir/<note title>`.
pub fn output_path(override_path: Option<PathBuf>, obsidian_dir: &Path, title: &str) -> PathBuf {
    override_path.unwrap_or_else(|| obsidian_dir.join(title))
}

/// Ensures the parent directory of `path` exists.
pub fn ensure_parent_dir(path: &Path) -> io::Result<()> {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => fs::create_dir_all(parent),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use tempfile::tempdir;

    fn at(hour: u32, min: u32, sec: u32) -> DateTime<Local> {
        Local.with_ymd_and_hms(2026, 1, 2, hour, min, sec).single().expect("valid local time")
    }

    #[test]
    fn header_bytes_are_exact() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("a.md");
        write_header(&path, &at(9, 5, 0)).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "# 🧠 Reunión\n\n🕒 Inicio: 09:05\n\n---\n\n"
        );
    }

    #[test]
    fn exclusive_create_fails_when_file_exists_and_keeps_content() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("a.md");
        fs::write(&path, "previous").unwrap();
        let error = write_header(&path, &at(9, 5, 0)).expect_err("must not overwrite");
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read_to_string(&path).unwrap(), "previous");
    }

    #[test]
    fn append_writes_trimmed_block_format() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("a.md");
        write_header(&path, &at(9, 5, 0)).unwrap();
        append_text(&path, "10:00:01", "  Hola mundo \n").unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "# 🧠 Reunión\n\n🕒 Inicio: 09:05\n\n---\n\n**[10:00:01]**\nHola mundo\n\n"
        );
    }

    #[test]
    fn marker_is_prepended_as_its_own_block_before_text() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("a.md");
        write_header(&path, &at(9, 5, 0)).unwrap();
        append_text(&path, "10:00:01", SPEAKER_CHANGE_MARKER).unwrap();
        append_text(&path, "10:00:01", "Hola").unwrap();
        let content = fs::read_to_string(&path).unwrap();
        let marker_at = content.find(SPEAKER_CHANGE_MARKER).expect("marker");
        let text_at = content.find("Hola").expect("text");
        assert!(marker_at < text_at);
        assert!(content.ends_with(&format!(
            "**[10:00:01]**\n{SPEAKER_CHANGE_MARKER}\n\n**[10:00:01]**\nHola\n\n"
        )));
    }

    #[test]
    fn note_title_matches_pattern() {
        let title = note_title(&at(14, 3, 7), "abcdef01");
        assert_eq!(title, "Reunión - 2026-01-02 14-03-07-abcdef01.md");
    }

    #[test]
    fn title_suffix_is_eight_lowercase_hex_chars() {
        let suffix = title_suffix(0xDEAD_BEEF_0123_4567);
        assert_eq!(suffix.len(), TITLE_SUFFIX_HEX_LEN);
        assert!(suffix.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert_eq!(suffix, "deadbeef");
    }

    #[test]
    fn output_path_prefers_override() {
        let title = "t.md";
        assert_eq!(
            output_path(Some(PathBuf::from("/x/o.md")), Path::new("/vault"), title),
            PathBuf::from("/x/o.md")
        );
        assert_eq!(
            output_path(None, Path::new("/vault"), title),
            PathBuf::from("/vault/t.md")
        );
    }

    #[test]
    fn ensure_parent_dir_creates_missing_directories() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("nested").join("a.md");
        ensure_parent_dir(&path).unwrap();
        assert!(path.parent().unwrap().is_dir());
    }
}

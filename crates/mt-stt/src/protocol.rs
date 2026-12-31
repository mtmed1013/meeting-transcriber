//! GUI JSON-lines protocol: one JSON object per line, `event` key first,
//! flushed after every line. Semantically identical to `meeting_transcriber.py`.

use serde::Serialize;
use std::io::{self, Write};

/// Decimal places kept for `elapsed` and `pending` (Python `round(x, 3)`).
pub const NUMBER_DECIMALS: i32 = 3;
const DECIMAL_SCALE: f64 = 1_000.0;
const _: () = assert!(DECIMAL_SCALE as i64 == 10_i64.pow(NUMBER_DECIMALS as u32));

/// One event sent to the GUI. Serde emits the `event` tag first.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum GuiEvent {
    /// The engine is being loaded.
    LoadingEngine { engine: String },
    /// The note file was created and the engine is ready.
    Ready { file_path: String, engine: String },
    /// A block was transcribed and appended to the note.
    BlockSaved {
        timestamp: String,
        elapsed: f64,
        pending: f64,
    },
    /// A graceful stop was requested (emitted once).
    Stopping,
    /// The session finished and the note is complete.
    Finished { file_path: String },
    /// A fatal error occurred.
    Error { message: String },
}

/// Rounds to [`NUMBER_DECIMALS`] decimals, matching Python's `round(x, 3)`.
pub fn round_decimals(value: f64) -> f64 {
    (value * DECIMAL_SCALE).round() / DECIMAL_SCALE
}

/// Serializes one event as a single JSON line without the trailing newline.
pub fn format_event(event: &GuiEvent) -> String {
    serde_json::to_string(event).expect("GuiEvent serialization cannot fail")
}

/// Destination of GUI events. Implementations decide whether events are emitted.
pub trait EventSink {
    /// Emits one event; silently does nothing when events are disabled.
    fn emit(&mut self, event: &GuiEvent) -> io::Result<()>;
}

/// Writes events as JSON lines to `writer` when `enabled`; otherwise emits nothing.
#[derive(Debug)]
pub struct JsonLineSink<W: Write> {
    enabled: bool,
    writer: W,
}

impl<W: Write> JsonLineSink<W> {
    /// Creates a sink over `writer`; when `enabled` is false no bytes are written.
    pub fn new(enabled: bool, writer: W) -> Self {
        Self { enabled, writer }
    }

    /// Consumes the sink and returns the underlying writer.
    pub fn into_inner(self) -> W {
        self.writer
    }
}

impl<W: Write> EventSink for JsonLineSink<W> {
    fn emit(&mut self, event: &GuiEvent) -> io::Result<()> {
        if !self.enabled {
            return Ok(());
        }
        writeln!(self.writer, "{}", format_event(event))?;
        self.writer.flush()
    }
}

/// Event sink that discards everything (used when `--gui-events` is absent).
#[derive(Debug, Default)]
pub struct NullSink;

impl EventSink for NullSink {
    fn emit(&mut self, _event: &GuiEvent) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn parse(line: &str) -> Value {
        serde_json::from_str(line).expect("valid JSON")
    }

    #[test]
    fn each_variant_has_exact_fields_and_event_first() {
        let cases = [
            (
                GuiEvent::LoadingEngine { engine: "tinyasr".into() },
                r#"{"event":"loading_engine","engine":"tinyasr"}"#,
            ),
            (
                GuiEvent::Ready { file_path: "/v/a.md".into(), engine: "TinyASR".into() },
                r#"{"event":"ready","file_path":"/v/a.md","engine":"TinyASR"}"#,
            ),
            (GuiEvent::Stopping, r#"{"event":"stopping"}"#),
            (
                GuiEvent::Finished { file_path: "/v/a.md".into() },
                r#"{"event":"finished","file_path":"/v/a.md"}"#,
            ),
            (
                GuiEvent::Error { message: "boom".into() },
                r#"{"event":"error","message":"boom"}"#,
            ),
        ];
        for (event, expected) in cases {
            let line = format_event(&event);
            assert!(!line.contains('\n'));
            assert!(line.starts_with(r#"{"event":"#), "event key first: {line}");
            assert_eq!(parse(&line), parse(expected));
        }
    }

    #[test]
    fn block_saved_has_exact_key_set_and_numeric_types() {
        let line = format_event(&GuiEvent::BlockSaved {
            timestamp: "2026-01-02T10:00:00".into(),
            elapsed: round_decimals(1.23456),
            pending: round_decimals(0.5),
        });
        let value = parse(&line);
        let object = value.as_object().expect("object");
        let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["elapsed", "event", "pending", "timestamp"]);
        assert_eq!(value["event"], "block_saved");
        assert_eq!(value["elapsed"], 1.235);
        assert_eq!(value["pending"], 0.5);
        assert!(value["elapsed"].is_f64());
    }

    #[test]
    fn round_decimals_matches_three_places() {
        assert_eq!(round_decimals(1.0004), 1.0);
        assert_eq!(round_decimals(1.0006), 1.001);
        assert_eq!(round_decimals(0.0), 0.0);
    }

    #[test]
    fn utf8_and_emoji_round_trip_in_single_line() {
        let message = "Reunión 🧠 — sin modelo";
        let line = format_event(&GuiEvent::Error { message: message.into() });
        assert!(!line.contains('\n'));
        assert_eq!(parse(&line)["message"], message);
    }

    #[test]
    fn sink_writes_one_line_per_event_and_flushes_each() {
        let mut sink = JsonLineSink::new(true, FlushCounter::default());
        sink.emit(&GuiEvent::LoadingEngine { engine: "x".into() }).unwrap();
        sink.emit(&GuiEvent::Stopping).unwrap();
        let writer = sink.into_inner();
        assert_eq!(
            writer.text,
            "{\"event\":\"loading_engine\",\"engine\":\"x\"}\n{\"event\":\"stopping\"}\n"
        );
        assert_eq!(writer.flushes, 2);
    }

    #[test]
    fn disabled_sink_emits_nothing_and_never_flushes() {
        let mut sink = JsonLineSink::new(false, FlushCounter::default());
        sink.emit(&GuiEvent::Stopping).unwrap();
        let writer = sink.into_inner();
        assert!(writer.text.is_empty());
        assert_eq!(writer.flushes, 0);
    }

    #[derive(Default)]
    struct FlushCounter {
        text: String,
        flushes: usize,
    }

    impl Write for FlushCounter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.text.push_str(std::str::from_utf8(buf).expect("utf8"));
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            self.flushes += 1;
            Ok(())
        }
    }
}

//! Behaviour of `session::flush_block`, ported from `flush_buffer` in meeting_transcriber.py.

mod common;

use chrono::{Local, TimeZone};
use common::{FakeClock, FakeEngine, FixedDetector, Log, RecordingEvents, lines};
use mt_stt::note;
use mt_stt::protocol::GuiEvent;
use mt_stt::session::{FlushDeps, Platform, flush_block};
use std::fs;
use std::time::Duration;
use tempfile::tempdir;

const SECOND: usize = mt_stt::SAMPLE_RATE;

fn note_with_header(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("note.md");
    note::write_header(&path, &Local.with_ymd_and_hms(2026, 1, 2, 9, 5, 0).unwrap()).unwrap();
    path
}

struct Harness {
    engine: FakeEngine,
    detector: FixedDetector,
    clock: FakeClock,
    log: Log,
    events: RecordingEvents,
}

impl Harness {
    fn new(engine: FakeEngine, step: Duration, marker_answer: bool) -> Self {
        Self {
            engine,
            detector: FixedDetector { answer: marker_answer, calls: Default::default() },
            clock: FakeClock::new(step),
            log: Log::new(),
            events: RecordingEvents::default(),
        }
    }

    fn flush(&mut self, path: &std::path::Path, audio: Vec<f32>, platform: Platform) -> Result<(), mt_stt::session::FlushError> {
        let mut deps = FlushDeps {
            transcriber: &self.engine,
            detector: &mut self.detector,
            clock: &self.clock,
            log: &self.log,
            events: &mut self.events,
            note_path: path,
            platform,
        };
        let when = Local.with_ymd_and_hms(2026, 1, 2, 10, 0, 1).single().unwrap();
        flush_block(&mut deps, audio, 2.0, Some(when))
    }
}

fn linux() -> Platform {
    Platform { is_windows: false, speaker_markers: false }
}

#[test]
fn saved_block_emits_block_saved_with_exact_keys_and_rounded_numbers() {
    let dir = tempdir().unwrap();
    let path = note_with_header(dir.path());
    let mut h = Harness::new(FakeEngine::new("TinyASR", "Hola mundo"), Duration::from_millis(1234), false);

    h.flush(&path, vec![0.0; 30 * SECOND], linux()).unwrap();

    assert_eq!(h.events.events.len(), 1);
    let line = serde_json::to_string(&h.events.events[0]).unwrap();
    let value: serde_json::Value = serde_json::from_str(&line).unwrap();
    let mut keys: Vec<&str> = value.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["elapsed", "event", "pending", "timestamp"]);
    assert_eq!(value["event"], "block_saved");
    assert_eq!(value["timestamp"], "2026-01-02T10:00:01");
    assert_eq!(value["elapsed"], 1.234);
    assert_eq!(value["pending"], 2.0);
    let content = fs::read_to_string(&path).unwrap();
    assert!(content.ends_with("**[10:00:01]**\nHola mundo\n\n"));
}

#[test]
fn silent_block_writes_nothing_and_emits_no_event() {
    let dir = tempdir().unwrap();
    let path = note_with_header(dir.path());
    let before = fs::read_to_string(&path).unwrap();
    let mut h = Harness::new(FakeEngine::new("TinyASR", "   "), Duration::from_millis(5), false);

    h.flush(&path, vec![0.0; SECOND], linux()).unwrap();

    assert_eq!(fs::read_to_string(&path).unwrap(), before);
    assert!(h.events.events.is_empty());
    let logs = lines(&h.log);
    assert!(logs.iter().any(|l| l == "⚠️ Sin voz o texto detectado en este bloque"));
    assert!(!logs.iter().any(|l| l == "📝 Texto guardado"));
}

#[test]
fn empty_buffer_does_nothing() {
    let dir = tempdir().unwrap();
    let path = note_with_header(dir.path());
    let mut h = Harness::new(FakeEngine::new("TinyASR", "x"), Duration::from_millis(5), false);
    h.flush(&path, Vec::new(), linux()).unwrap();
    assert!(h.engine.calls.borrow().is_empty());
    assert!(h.events.events.is_empty());
}

#[test]
fn whisper_short_block_is_skipped_on_non_windows() {
    let dir = tempdir().unwrap();
    let path = note_with_header(dir.path());
    let mut h = Harness::new(FakeEngine::new("Whisper small", "x"), Duration::from_millis(5), false);

    h.flush(&path, vec![0.0; SECOND], linux()).unwrap();

    assert!(h.engine.calls.borrow().is_empty());
    assert!(h.events.events.is_empty());
    assert!(lines(&h.log).contains(&"⚠️ Audio muy corto, se omite".to_string()));
}

#[test]
fn whisper_short_block_is_zero_padded_to_one_and_a_half_seconds_on_windows() {
    let dir = tempdir().unwrap();
    let path = note_with_header(dir.path());
    let mut h = Harness::new(FakeEngine::new("Whisper small", "x"), Duration::from_millis(5), false);
    let windows = Platform { is_windows: true, speaker_markers: false };

    h.flush(&path, vec![0.0; SECOND], windows).unwrap();

    assert_eq!(h.engine.calls.borrow().as_slice(), &[mt_stt::session::whisper_min_samples()]);
}

#[test]
fn speaker_marker_is_written_before_text_only_when_text_and_detector_true() {
    let dir = tempdir().unwrap();
    let path = note_with_header(dir.path());
    let mut h = Harness::new(FakeEngine::new("TinyASR", "Hola"), Duration::from_millis(5), true);
    let markers_on = Platform { is_windows: false, speaker_markers: true };

    h.flush(&path, vec![0.0; SECOND], markers_on).unwrap();

    let content = fs::read_to_string(&path).unwrap();
    let marker_at = content.find(note::SPEAKER_CHANGE_MARKER).expect("marker written");
    let text_at = content.find("Hola").expect("text written");
    assert!(marker_at < text_at);
    assert_eq!(h.detector.calls.get(), 1);
}

#[test]
fn speaker_marker_absent_when_detector_false_or_markers_disabled_or_no_text() {
    let dir = tempdir().unwrap();
    let path = note_with_header(dir.path());

    let mut detector_false = Harness::new(FakeEngine::new("TinyASR", "Hola"), Duration::from_millis(5), false);
    detector_false.flush(&path, vec![0.0; SECOND], Platform { is_windows: false, speaker_markers: true }).unwrap();

    let mut markers_off = Harness::new(FakeEngine::new("TinyASR", "Hola"), Duration::from_millis(5), true);
    markers_off.flush(&path, vec![0.0; SECOND], linux()).unwrap();
    assert_eq!(markers_off.detector.calls.get(), 0);

    let mut silent = Harness::new(FakeEngine::new("TinyASR", ""), Duration::from_millis(5), true);
    silent.flush(&path, vec![0.0; SECOND], Platform { is_windows: false, speaker_markers: true }).unwrap();
    assert_eq!(silent.detector.calls.get(), 0);

    assert!(!fs::read_to_string(&path).unwrap().contains(note::SPEAKER_CHANGE_MARKER));
}

#[test]
fn lag_warning_when_elapsed_exceeds_audio_duration() {
    let dir = tempdir().unwrap();
    let path = note_with_header(dir.path());
    let mut slow = Harness::new(FakeEngine::new("TinyASR", "x"), Duration::from_secs(3), false);
    slow.flush(&path, vec![0.0; SECOND], linux()).unwrap();
    assert!(lines(&slow.log).contains(&"⚠️ El motor procesa más lento que la captura; se está acumulando retraso".to_string()));

    let mut fast = Harness::new(FakeEngine::new("TinyASR", "x"), Duration::from_millis(100), false);
    fast.flush(&path, vec![0.0; SECOND], linux()).unwrap();
    assert!(!lines(&fast.log).iter().any(|l| l.contains("más lento")));
}

#[test]
fn success_logs_text_saved_and_progress_line() {
    let dir = tempdir().unwrap();
    let path = note_with_header(dir.path());
    let mut h = Harness::new(FakeEngine::new("TinyASR", "Hola"), Duration::from_millis(1250), false);

    h.flush(&path, vec![0.0; SECOND], linux()).unwrap();

    let logs = lines(&h.log);
    assert!(logs.contains(&"📝 Texto guardado".to_string()));
    assert!(logs.contains(&"🧠 Transcribiendo 1.0s con TinyASR...".to_string()));
    assert!(logs.contains(&"📊 TinyASR: 1.2s de procesamiento; audio pendiente=2.0s".to_string()));
}

#[test]
fn engine_error_propagates_and_writes_nothing() {
    let dir = tempdir().unwrap();
    let path = note_with_header(dir.path());
    let before = fs::read_to_string(&path).unwrap();
    let mut engine = FakeEngine::new("TinyASR", "x");
    engine.fail = true;
    let mut h = Harness::new(engine, Duration::from_millis(5), false);

    let result = h.flush(&path, vec![0.0; SECOND], linux());

    assert!(result.is_err());
    assert_eq!(fs::read_to_string(&path).unwrap(), before);
    assert!(h.events.events.is_empty());
}

#[test]
fn block_saved_event_is_the_only_event_kind_emitted_by_flush() {
    let dir = tempdir().unwrap();
    let path = note_with_header(dir.path());
    let mut h = Harness::new(FakeEngine::new("TinyASR", "Hola"), Duration::from_millis(5), false);
    h.flush(&path, vec![0.0; SECOND], linux()).unwrap();
    assert!(matches!(h.events.events.as_slice(), [GuiEvent::BlockSaved { .. }]));
}

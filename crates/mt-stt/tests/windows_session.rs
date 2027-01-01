//! Live Windows session over scripted captures, ported from `tests/test_windows_audio.py`.

mod common;

use common::{FakeClock, FakeEngine, FixedDetector, Log, RecordingEvents, lines};
use mt_stt::capture::windows::mixer::{MixedWindow, WINDOW_FRAMES};
use mt_stt::capture::windows::queue::WindowSender;
use mt_stt::capture::windows::session::{capture_with_retries, run_session};
use mt_stt::capture::windows::supervisor::{CaptureError, ERROR_NO_AUDIO};
use mt_stt::clock::MonoClock;
use mt_stt::note;
use mt_stt::protocol::GuiEvent;
use mt_stt::session::{BLOCK_SAMPLES, FlushDeps, FlushError, Platform};
use mt_stt::stop::StopSignal;
use mt_stt::transcriber::{Transcriber, TranscriberError};
use std::cell::{Cell, RefCell};
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Monotonic time at which the session starts.
const ORIGIN_NS: i64 = 100_000_000_000;
const WINDOW_NS: i64 = 50_000_000;
const WINDOWS_PER_BLOCK: usize = BLOCK_SAMPLES / WINDOW_FRAMES;

struct FixedMono;

impl MonoClock for FixedMono {
    fn now_ns(&self) -> i64 {
        ORIGIN_NS
    }
}

fn send_windows(output: &WindowSender, first_start_ns: i64, count: usize) {
    for index in 0..count as i64 {
        output.send(MixedWindow { start_ns: first_start_ns + index * WINDOW_NS, samples: vec![0.5; WINDOW_FRAMES] });
    }
}

struct Session {
    result: Result<Vec<String>, FlushError>,
    blocks: Vec<usize>,
    events: Vec<GuiEvent>,
    note: String,
    log: Vec<String>,
    stopped: bool,
}

fn run(engine: FakeEngine, stop_requested: bool, capture: impl FnOnce(WindowSender) -> Vec<String> + Send) -> Session {
    let dir = tempfile::tempdir().unwrap();
    let note_path = dir.path().join("nota.md");
    let clock = FakeClock::new(Duration::from_secs(1));
    note::write_header(&note_path, &clock.local).unwrap();
    let mut detector = FixedDetector { answer: false, calls: Cell::new(0) };
    let log = Log::new();
    let mut events = RecordingEvents::default();
    let stop = StopSignal::new();
    let mut deps = FlushDeps {
        transcriber: &engine,
        detector: &mut detector,
        clock: &clock,
        log: &log,
        events: &mut events,
        note_path: &note_path,
        platform: Platform { is_windows: true, speaker_markers: false },
    };
    let result = run_session(capture, &mut deps, &FixedMono, &stop, &|| stop_requested);
    Session {
        result,
        blocks: engine.calls.borrow().clone(),
        events: events.events,
        note: std::fs::read_to_string(&note_path).unwrap(),
        log: lines(&log),
        stopped: stop.is_requested(),
    }
}

#[test]
fn every_queued_window_is_transcribed_with_the_time_it_was_captured() {
    let session = run(FakeEngine::new("TinyASR", "hola"), false, |output| {
        // Captured from 3 s before the session clock was read; the rest comes after a 60 s gap.
        send_windows(&output, ORIGIN_NS - 3_000_000_000, WINDOWS_PER_BLOCK);
        send_windows(&output, ORIGIN_NS + 87_000_000_000, 10);
        Vec::new()
    });
    assert_eq!(session.result.unwrap(), Vec::<String>::new());
    assert_eq!(session.blocks, [BLOCK_SAMPLES, 10 * WINDOW_FRAMES]);
    // The fake wall clock is fixed at 12:00:00.
    assert!(session.note.contains("**[11:59:57]**\nhola\n\n**[12:01:27]**\nhola"), "{}", session.note);
    let timestamps: Vec<_> = session
        .events
        .iter()
        .filter_map(|event| match event {
            GuiEvent::BlockSaved { timestamp, .. } => Some(timestamp.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(timestamps, ["2026-01-02T11:59:57", "2026-01-02T12:01:27"]);
    assert!(session.log[0].starts_with("⏱️ Primer bloque: 30s de audio recibido, más el tiempo de TinyASR"));
}

#[test]
fn a_user_stop_is_announced_once_before_the_last_block() {
    let session = run(FakeEngine::new("TinyASR", "hola"), true, |output| {
        send_windows(&output, ORIGIN_NS, 10);
        Vec::new()
    });
    assert!(matches!(session.events.as_slice(), [GuiEvent::Stopping, GuiEvent::BlockSaved { .. }]));
    assert!(session.stopped);
    assert_eq!(session.log.iter().filter(|line| line.contains("Finalizando reunión")).count(), 1);
}

#[test]
fn a_capture_that_ends_by_itself_is_not_announced_as_a_user_stop() {
    let session = run(FakeEngine::new("TinyASR", "hola"), false, |_| vec!["sin dispositivos".into()]);
    assert_eq!(session.result.unwrap(), ["sin dispositivos"]);
    assert!(session.events.is_empty());
}

#[test]
fn an_engine_failure_stops_the_capture() {
    let engine = FakeEngine { fail: true, ..FakeEngine::new("TinyASR", "") };
    let session = run(engine, false, |output| {
        send_windows(&output, ORIGIN_NS, 1);
        Vec::new()
    });
    assert!(matches!(session.result, Err(FlushError::Engine(_))));
    assert!(session.stopped);
}

struct PanickingEngine;

impl Transcriber for PanickingEngine {
    fn name(&self) -> &str {
        "TinyASR"
    }
    fn transcribe(&self, _audio: &[f32]) -> Result<String, TranscriberError> {
        panic!("engine bug")
    }
}

#[test]
fn an_engine_panic_still_stops_the_capture_thread() {
    let dir = tempfile::tempdir().unwrap();
    let stop = StopSignal::new();
    let saw_stop = AtomicBool::new(false);
    let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let mut deps = FlushDeps {
            transcriber: &PanickingEngine,
            detector: &mut FixedDetector { answer: false, calls: Cell::new(0) },
            clock: &FakeClock::new(Duration::ZERO),
            log: &Log::new(),
            events: &mut RecordingEvents::default(),
            note_path: &dir.path().join("nota.md"),
            platform: Platform { is_windows: true, speaker_markers: false },
        };
        let capture = |output: WindowSender| {
            send_windows(&output, ORIGIN_NS, WINDOWS_PER_BLOCK);
            // Bounded, so that a missing stop fails the test instead of hanging it.
            let stopped = (0..50_000_000).any(|_| {
                std::thread::yield_now();
                stop.is_requested()
            });
            saw_stop.store(stopped, Ordering::SeqCst);
            Vec::new()
        };
        let _ = run_session(capture, &mut deps, &FixedMono, &stop, &|| false);
    }));
    assert!(outcome.is_err());
    assert!(saw_stop.load(Ordering::SeqCst));
}

#[test]
fn a_transient_capture_failure_is_retried_and_never_stops_the_session() {
    let stop = StopSignal::new();
    let log = Log::new();
    let attempts = Cell::new(0);
    let waits = RefCell::new(Vec::new());
    let errors = capture_with_retries(
        |_| {
            attempts.set(attempts.get() + 1);
            match attempts.get() {
                1..=5 => Err(CaptureError::Interrupted("AUDCLNT_E_DEVICE_INVALIDATED".into())),
                _ => Ok(()),
            }
        },
        &stop,
        |duration| waits.borrow_mut().push(duration.as_secs()),
        &log,
    );
    assert!(errors.is_empty());
    assert!(!stop.is_requested());
    assert_eq!(attempts.get(), 6);
    assert_eq!(*waits.borrow(), [2, 4, 8, 10, 10]);
    assert_eq!(
        lines(&log)[0],
        "⚠️ La captura de audio Windows se detuvo (AUDCLNT_E_DEVICE_INVALIDATED); se reintenta en 2s"
    );
}

#[test]
fn a_capture_without_any_audio_stops_the_session_with_its_cause() {
    let stop = StopSignal::new();
    let errors = capture_with_retries(
        |errors| {
            errors.push("Captura micrófono: COM".into());
            Err(ERROR_NO_AUDIO)
        },
        &stop,
        |_| panic!("it must not wait"),
        &Log::new(),
    );
    assert!(stop.is_requested());
    assert_eq!(errors, ["Captura micrófono: COM".to_string(), ERROR_NO_AUDIO.to_string()]);
}

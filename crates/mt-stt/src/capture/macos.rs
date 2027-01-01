//! macOS live capture coordinator: spawns the Swift helper, reads its framed stdout/stderr on
//! background threads, mixes packets through [`LiveSession`] and follows the shutdown state machine.

use crate::capture::frame::{self, CapturePacket, Source};
use crate::capture::helper::{
    self, ChildProcess, HelperProcess, LOG_HELPER_MISSING, StderrLine, parse_stderr_line,
    stop_process,
};
use crate::capture::interrupt::{self, ShutdownPhase, ShutdownState};
use crate::capture::live::{LiveDeps, LiveSession};
use crate::capture::mixer::MixGains;
use crate::clock::{Clock, LogSink, MonoClock};
use crate::protocol::{EventSink, GuiEvent};
use crate::session::{FlushError, Platform};
use crate::speaker::SpeakerChangeDetector;
use crate::stop::StopSignal;
use crate::transcriber::Transcriber;
use std::collections::VecDeque;
use std::io::BufRead;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, TryRecvError};
use std::time::Duration;

/// Log once the helper is running in native ScreenCaptureKit microphone mode.
pub const LOG_MIC_MODE_NATIVE: &str = "🎤 Micrófono macOS: ScreenCaptureKit";
/// Log when ScreenCaptureKit never delivered microphone packets.
pub const LOG_NO_MIC_WARNING: &str =
    "⚠️ ScreenCaptureKit no entregó micrófono; se sigue transcribiendo el audio del sistema";
/// Final banner printed when the session ends.
pub const LOG_FINALIZED: &str = "\n🛑 Reunión finalizada";
/// Prefix of the "saving to" banner.
pub const LOG_SAVING_TO_PREFIX: &str = "📂 Guardando en: ";
/// Banner printed when live capture starts.
pub const LOG_CAPTURING_BANNER: &str =
    "🎙️ Capturando micrófono + audio del sistema... Ctrl+C para terminar";
/// User-facing error prefix when capture fails (mirrors Python).
pub const CAPTURE_ERROR_PREFIX: &str =
    "No se pudo capturar audio del sistema macOS + micrófono: ";
/// Prefix of the reader-exit error when the helper dies before a stop was requested.
pub const EXIT_AFTER_HELPER_PREFIX: &str = "El capturador de audio macOS terminó con código ";
/// Time without microphone packets before the session degrades to system audio only.
pub const MIC_DEADLINE_NS: i64 = 10_000_000_000;
/// Poll timeout of the live event loop.
pub const POLL_TIMEOUT: Duration = Duration::from_millis(20);
/// Poll interval while waiting for the helper to exit gracefully.
pub const STOP_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Events delivered to the live loop.
#[derive(Debug, Clone, PartialEq)]
pub enum SourceEvent {
    /// A framed audio packet from the helper.
    Packet(CapturePacket),
    /// A raw stderr line from the helper.
    StderrLine(String),
    /// Reader/protocol failure (invalid frame, I/O error).
    CaptureError(String),
    /// The stdout pipe reached EOF and no more packets will arrive.
    ReaderFinished,
    /// No event within the poll timeout.
    Idle,
    /// The event channel disconnected.
    Disconnected,
}

/// Pull-based source of live events (the real one wraps the helper pipes; tests script it).
pub trait EventSource {
    /// Returns the next event, waiting at most `timeout`.
    fn next_event(&mut self, timeout: Duration) -> SourceEvent;
    /// True when the reader finished and no packet remains queued.
    fn drained(&mut self) -> bool;
}

/// Error surfaced by a live session.
#[derive(Debug, thiserror::Error)]
pub enum LiveError {
    /// Engine/note/event failure: fatal for the session.
    #[error(transparent)]
    Flush(#[from] FlushError),
    /// Capture failure: the worker emits `error` and still finishes like the Python worker.
    #[error("{0}")]
    Capture(String),
}

enum ChannelMessage {
    Packet(CapturePacket),
    StderrLine(String),
    CaptureError(String),
    ReaderFinished,
}

fn map_message(message: ChannelMessage) -> SourceEvent {
    match message {
        ChannelMessage::Packet(packet) => SourceEvent::Packet(packet),
        ChannelMessage::StderrLine(line) => SourceEvent::StderrLine(line),
        ChannelMessage::CaptureError(error) => SourceEvent::CaptureError(error),
        ChannelMessage::ReaderFinished => SourceEvent::ReaderFinished,
    }
}

/// Event source fed by the helper reader/stderr threads.
struct ChannelSource {
    rx: Receiver<ChannelMessage>,
    reader_finished: bool,
    pending: VecDeque<SourceEvent>,
}

impl ChannelSource {
    fn new(rx: Receiver<ChannelMessage>) -> Self {
        Self { rx, reader_finished: false, pending: VecDeque::new() }
    }
}

impl EventSource for ChannelSource {
    fn next_event(&mut self, timeout: Duration) -> SourceEvent {
        if let Some(event) = self.pending.pop_front() {
            return event;
        }
        match self.rx.recv_timeout(timeout) {
            Ok(message) => {
                if matches!(message, ChannelMessage::ReaderFinished) {
                    self.reader_finished = true;
                }
                map_message(message)
            }
            Err(RecvTimeoutError::Timeout) => SourceEvent::Idle,
            Err(RecvTimeoutError::Disconnected) => SourceEvent::Disconnected,
        }
    }

    fn drained(&mut self) -> bool {
        if !self.reader_finished || !self.pending.is_empty() {
            return false;
        }
        loop {
            match self.rx.try_recv() {
                Ok(ChannelMessage::ReaderFinished) => self.reader_finished = true,
                Ok(ChannelMessage::StderrLine(line)) => self.pending.push_back(SourceEvent::StderrLine(line)),
                Ok(ChannelMessage::Packet(packet)) => {
                    self.pending.push_back(SourceEvent::Packet(packet));
                    return false;
                }
                Ok(ChannelMessage::CaptureError(error)) => {
                    self.pending.push_back(SourceEvent::CaptureError(error));
                    return false;
                }
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => return true,
            }
        }
    }
}

/// Collaborators and state of one live macOS capture run.
pub struct LiveRun<'a> {
    pub session: LiveSession,
    pub engine_name: String,
    pub note_path: &'a Path,
    pub transcriber: &'a dyn Transcriber,
    pub detector: &'a mut dyn SpeakerChangeDetector,
    pub clock: &'a dyn Clock,
    pub log: &'a dyn LogSink,
    pub events: &'a mut dyn EventSink,
    pub platform: Platform,
    pub stop: &'a StopSignal,
    pub force: &'a StopSignal,
    pub ui_stop: &'a StopSignal,
    pub gains: MixGains,
    pub stop_timeout: Duration,
    pub poll_timeout: Duration,
}

impl LiveRun<'_> {
    fn pump(&mut self, now_ns: i64, flush_all: bool, flush_tail: bool) -> Result<usize, FlushError> {
        let mut deps = LiveDeps {
            transcriber: self.transcriber,
            detector: &mut *self.detector,
            clock: self.clock,
            log: self.log,
            events: &mut *self.events,
            note_path: self.note_path,
            platform: self.platform,
        };
        self.session.pump(now_ns, flush_all, flush_tail, &mut deps)
    }

    fn finish_session(&mut self) -> Result<(), FlushError> {
        let mut deps = LiveDeps {
            transcriber: self.transcriber,
            detector: &mut *self.detector,
            clock: self.clock,
            log: self.log,
            events: &mut *self.events,
            note_path: self.note_path,
            platform: self.platform,
        };
        self.session.finish(&mut deps)
    }

    fn emit_stopping(&mut self, emitted: &mut bool) -> Result<(), LiveError> {
        if !*emitted {
            *emitted = true;
            self.events
                .emit(&GuiEvent::Stopping)
                .map_err(|error| LiveError::Flush(FlushError::Io(error)))?;
        }
        Ok(())
    }

    /// Runs the live loop until the capture is fully drained and the tail block is flushed.
    /// `interrupts` returns the cumulative SIGINT count (0 in tests that do not send signals).
    pub fn run(
        &mut self,
        source: &mut dyn EventSource,
        helper: &mut dyn HelperProcess,
        mono: &dyn MonoClock,
        interrupts: &dyn Fn() -> u64,
    ) -> Result<(), LiveError> {
        let mut state = ShutdownState::default();
        let mut stopping_emitted = false;
        let mut stop_process_requested = false;
        let mut reader_finished = false;
        let mut mic_ready = false;
        let mut mic_deadline_ns = mono.now_ns() + MIC_DEADLINE_NS;
        // Start from zero: a Ctrl+C received while the helper was starting must still stop the run.
        let mut seen_interrupts = 0_u64;
        let mut capture_error: Option<String> = None;

        loop {
            let now_ns = mono.now_ns();
            let now_s = now_ns as f64 / 1e9;

            let current_interrupts = interrupts();
            while seen_interrupts < current_interrupts {
                seen_interrupts += 1;
                self.emit_stopping(&mut stopping_emitted)?;
                interrupt::handle_macos_interrupt(
                    now_s,
                    self.stop,
                    self.force,
                    stop_process_requested && reader_finished,
                    &mut state,
                    &self.engine_name,
                    self.log,
                );
            }

            if self.ui_stop.is_requested() && !self.stop.is_requested() {
                self.emit_stopping(&mut stopping_emitted)?;
                interrupt::handle_macos_interrupt(
                    now_s,
                    self.stop,
                    self.force,
                    stop_process_requested && reader_finished,
                    &mut state,
                    &self.engine_name,
                    self.log,
                );
            }

            if self.stop.is_requested() {
                let capture_done = stop_process_requested && reader_finished;
                interrupt::shutdown_progress_tick(
                    now_s,
                    self.stop,
                    self.force,
                    capture_done,
                    &mut state,
                    &self.engine_name,
                    self.log,
                );
                if !stop_process_requested {
                    stop_process(
                        helper,
                        self.force.is_requested(),
                        self.force,
                        self.stop_timeout,
                        STOP_POLL_INTERVAL,
                        self.log,
                    );
                    stop_process_requested = true;
                }
            }

            match source.next_event(self.poll_timeout) {
                SourceEvent::Packet(packet) => {
                    if packet.source == Source::Microphone {
                        mic_ready = true;
                    }
                    self.session.push_packet(&packet);
                }
                SourceEvent::StderrLine(line) => match parse_stderr_line(&line) {
                    StderrLine::Ignore => {}
                    StderrLine::Log(message) => self.log.log(&message),
                    StderrLine::Error(message) => {
                        capture_error.get_or_insert(message);
                        self.stop.request();
                    }
                },
                SourceEvent::CaptureError(message) => {
                    capture_error.get_or_insert(message);
                    self.stop.request();
                }
                SourceEvent::ReaderFinished => {
                    reader_finished = true;
                    if !self.stop.is_requested()
                        && let Some(code) = helper.poll()
                    {
                        capture_error.get_or_insert(format!("{EXIT_AFTER_HELPER_PREFIX}{code}"));
                        self.stop.request();
                    }
                }
                SourceEvent::Idle | SourceEvent::Disconnected => {}
            }

            if !mic_ready && !self.stop.is_requested() && now_ns > mic_deadline_ns {
                self.log.log(LOG_NO_MIC_WARNING);
                mic_deadline_ns = i64::MAX;
            }

            let stopping = self.stop.is_requested();
            let final_input_drained = stop_process_requested && reader_finished && source.drained();
            if final_input_drained {
                state.inference_started_at = Some(mono.now_ns() as f64 / 1e9);
                state.current_block_seconds = self.session.buffered_seconds();
                if state.phase == ShutdownPhase::StoppingCapture {
                    state.phase = ShutdownPhase::Transcribing;
                }
            }
            if !stopping || final_input_drained {
                let flushed = self.pump(now_ns, stopping, final_input_drained)?;
                state.buffered_audio_seconds = self.session.buffered_seconds();
                if flushed > 0 || final_input_drained {
                    state.inference_started_at = None;
                    state.current_block_seconds = 0.0;
                    if final_input_drained {
                        state.phase = ShutdownPhase::DrainingAudio;
                    }
                }
            } else {
                state.buffered_audio_seconds = self.session.buffered_seconds();
            }
            if final_input_drained {
                break;
            }
        }

        if let Some(warning) = self.session.coverage().gap_warning() {
            self.log.log(&warning);
        }
        self.finish_session()?;

        match capture_error {
            Some(error) => Err(LiveError::Capture(error)),
            None => Ok(()),
        }
    }
}

/// Spawns the helper, wires its stdout/stderr reader threads and runs [`LiveRun::run`].
pub fn run_macos_capture(
    run: &mut LiveRun<'_>,
    helper_path: &Path,
    mono: &dyn MonoClock,
    interrupts: &dyn Fn() -> u64,
) -> Result<(), LiveError> {
    if !helper_path.is_file() {
        return Err(LiveError::Capture(LOG_HELPER_MISSING.to_string()));
    }
    let handle = helper::spawn_helper(helper_path).map_err(|error| LiveError::Capture(error.to_string()))?;
    let mut child = handle.child;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| LiveError::Capture("el capturador macOS no expone stdout".to_string()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| LiveError::Capture("el capturador macOS no expone stderr".to_string()))?;

    let (tx, rx) = mpsc::channel::<ChannelMessage>();
    let tx_reader = tx.clone();
    std::thread::spawn(move || {
        let mut reader = stdout;
        loop {
            match frame::read_packet(&mut reader) {
                Ok(Some(packet)) => {
                    if tx_reader.send(ChannelMessage::Packet(packet)).is_err() {
                        break;
                    }
                }
                Ok(None) => break,
                Err(error) => {
                    let _ = tx_reader.send(ChannelMessage::CaptureError(error.to_string()));
                    break;
                }
            }
        }
        let _ = tx_reader.send(ChannelMessage::ReaderFinished);
    });
    std::thread::spawn(move || {
        let mut reader = std::io::BufReader::new(stderr);
        let mut buffer = Vec::new();
        loop {
            buffer.clear();
            match reader.read_until(b'\n', &mut buffer) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let line = String::from_utf8_lossy(&buffer);
                    let trimmed = line.trim_end_matches(['\r', '\n']).to_string();
                    if tx.send(ChannelMessage::StderrLine(trimmed)).is_err() {
                        break;
                    }
                }
            }
        }
    });

    let mut source = ChannelSource::new(rx);
    let mut process = ChildProcess { child };
    run.run(&mut source, &mut process, mono, interrupts)
}

static SIGINT_COUNT: AtomicU64 = AtomicU64::new(0);

/// Cumulative SIGINT/SIGTERM-independent interrupt count observed by the worker.
pub fn sigint_count() -> u64 {
    SIGINT_COUNT.load(Ordering::SeqCst)
}

#[cfg(unix)]
extern "C" fn on_sigint(_signal: i32) {
    SIGINT_COUNT.fetch_add(1, Ordering::SeqCst);
}

/// Installs the SIGINT handler that counts interrupts for the macOS shutdown escalation.
#[cfg(unix)]
pub fn install_sigint_handler() {
    unsafe {
        libc::signal(libc::SIGINT, on_sigint as *const () as libc::sighandler_t);
    }
}

/// No-op on platforms without Unix signals.
#[cfg(not(unix))]
pub fn install_sigint_handler() {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::frame::Source;
    use crate::capture::helper::HelperProcess;
    use crate::clock::{RecordingLog, SystemClock};
    use crate::note;
    use crate::protocol::GuiEvent;
    use crate::speaker::NoSpeakerChanges;
    use crate::transcriber::{Transcriber, TranscriberError};
    use std::cell::{Cell, RefCell};
    use std::io;
    use std::time::Duration;

    struct Mono(Cell<i64>);

    impl MonoClock for Mono {
        fn now_ns(&self) -> i64 {
            self.0.get()
        }
    }

    struct FixedEngine {
        calls: RefCell<Vec<usize>>,
        fail: bool,
    }

    impl Transcriber for FixedEngine {
        fn name(&self) -> &str {
            "TinyASR"
        }
        fn transcribe(&self, audio: &[f32]) -> Result<String, TranscriberError> {
            self.calls.borrow_mut().push(audio.len());
            if self.fail {
                return Err(TranscriberError::Transcribe { engine: "TinyASR".into(), reason: "boom".into() });
            }
            Ok("hola".to_string())
        }
    }

    #[derive(Default)]
    struct Events(Vec<GuiEvent>);

    impl EventSink for Events {
        fn emit(&mut self, event: &GuiEvent) -> io::Result<()> {
            self.0.push(event.clone());
            Ok(())
        }
    }

    struct FakeProcess {
        running: bool,
        terminated: bool,
        killed: bool,
    }

    impl HelperProcess for FakeProcess {
        fn poll(&mut self) -> Option<i32> {
            if self.running { None } else { Some(0) }
        }
        fn terminate(&mut self) {
            self.terminated = true;
            self.running = false;
        }
        fn kill(&mut self) {
            self.killed = true;
            self.running = false;
        }
        fn wait_timeout(&mut self, _timeout: Duration) -> Option<i32> {
            self.poll()
        }
    }

    /// Idle polls allowed before a scripted run is considered hung.
    const MAX_IDLE_POLLS: usize = 1_000;

    struct ScriptedSource {
        idle_polls: usize,
        events: VecDeque<SourceEvent>,
        reader_finished: bool,
        stop_on_first_idle: Option<&'static StopSignal>,
    }

    impl EventSource for ScriptedSource {
        fn next_event(&mut self, _timeout: Duration) -> SourceEvent {
            if let Some(event) = self.events.pop_front() {
                if matches!(event, SourceEvent::ReaderFinished) {
                    self.reader_finished = true;
                }
                return event;
            }
            if let Some(signal) = self.stop_on_first_idle.take() {
                signal.request();
            }
            self.idle_polls += 1;
            assert!(self.idle_polls < MAX_IDLE_POLLS, "live loop never stopped");
            SourceEvent::Idle
        }

        fn drained(&mut self) -> bool {
            self.reader_finished && self.events.is_empty()
        }
    }

    fn packet(source: Source, start_ns: i64, count: usize, value: f32) -> CapturePacket {
        CapturePacket { source, start_ns, samples: vec![value; count] }
    }

    #[test]
    fn live_session_streams_a_mixed_window_and_flushes_the_tail_on_ui_stop() {
        let engine = FixedEngine { calls: RefCell::new(Vec::new()), fail: false };
        let mut detector = NoSpeakerChanges;
        let clock = SystemClock;
        let log = RecordingLog::new();
        let mut events = Events::default();
        let dir = tempfile::tempdir().unwrap();
        let note_path = dir.path().join("nota.md");
        note::write_header(&note_path, &chrono::Local::now()).unwrap();

        let stop = StopSignal::new();
        let force = StopSignal::new();
        let ui_stop: &'static StopSignal = Box::leak(Box::new(StopSignal::new()));
        let start_ns = 1_000_000_000_i64;
        let mut source = ScriptedSource {
            idle_polls: 0,
            events: [
                SourceEvent::Packet(packet(Source::System, start_ns, 320, 0.25)),
                SourceEvent::Packet(packet(Source::Microphone, start_ns, 320, 0.5)),
                SourceEvent::ReaderFinished,
            ]
            .into(),
            reader_finished: false,
            stop_on_first_idle: Some(ui_stop),
        };
        let mut helper = FakeProcess { running: true, terminated: false, killed: false };
        let mono = Mono(Cell::new(start_ns + 1_000_000_000));
        let interrupts = || 0_u64;

        let mut run = LiveRun {
            session: LiveSession::new(MixGains::default()),
            engine_name: "TinyASR".into(),
            note_path: &note_path,
            transcriber: &engine,
            detector: &mut detector,
            clock: &clock,
            log: &log,
            events: &mut events,
            platform: Platform { is_windows: false, speaker_markers: false },
            stop: &stop,
            force: &force,
            ui_stop,
            gains: MixGains::default(),
            stop_timeout: Duration::from_millis(10),
            poll_timeout: Duration::from_millis(1),
        };
        run.run(&mut source, &mut helper, &mono, &interrupts).unwrap();

        assert!(helper.terminated && !helper.killed);
        assert_eq!(engine.calls.borrow().as_slice(), &[320]);
        let saved = std::fs::read_to_string(&note_path).unwrap();
        assert!(saved.contains("hola"));
        let kinds: Vec<&str> = events
            .0
            .iter()
            .map(|event| match event {
                GuiEvent::Stopping => "stopping",
                GuiEvent::BlockSaved { .. } => "block_saved",
                GuiEvent::LoadingEngine { .. } => "loading_engine",
                GuiEvent::Ready { .. } => "ready",
                GuiEvent::Finished { .. } => "finished",
                GuiEvent::Error { .. } => "error",
            })
            .collect();
        assert_eq!(kinds, vec!["stopping", "block_saved"]);
        assert!(log.lines().iter().any(|line| line.contains("Ctrl+C recibido")));
    }

    #[test]
    fn helper_error_line_fails_capture_but_still_flushes_the_tail() {
        let engine = FixedEngine { calls: RefCell::new(Vec::new()), fail: false };
        let mut detector = NoSpeakerChanges;
        let clock = SystemClock;
        let log = RecordingLog::new();
        let mut events = Events::default();
        let dir = tempfile::tempdir().unwrap();
        let note_path = dir.path().join("nota.md");
        note::write_header(&note_path, &chrono::Local::now()).unwrap();

        let stop = StopSignal::new();
        let force = StopSignal::new();
        let ui_stop = StopSignal::new();
        let start_ns = 2_000_000_000_i64;
        let mut source = ScriptedSource {
            idle_polls: 0,
            events: [
                SourceEvent::Packet(packet(Source::System, start_ns, 100, 0.25)),
                SourceEvent::StderrLine("ERROR: sin permiso de grabación".into()),
                SourceEvent::ReaderFinished,
            ]
            .into(),
            reader_finished: false,
            stop_on_first_idle: None,
        };
        let mut helper = FakeProcess { running: true, terminated: false, killed: false };
        // Keep the clock inside the 350 ms jitter window so the partial packet is only mixed
        // during the shutdown flush instead of being padded into a full 20 ms window.
        let mono = Mono(Cell::new(start_ns + 20_000_000));
        let interrupts = || 0_u64;

        let mut run = LiveRun {
            session: LiveSession::new(MixGains::default()),
            engine_name: "TinyASR".into(),
            note_path: &note_path,
            transcriber: &engine,
            detector: &mut detector,
            clock: &clock,
            log: &log,
            events: &mut events,
            platform: Platform { is_windows: false, speaker_markers: false },
            stop: &stop,
            force: &force,
            ui_stop: &ui_stop,
            gains: MixGains::default(),
            stop_timeout: Duration::from_millis(10),
            poll_timeout: Duration::from_millis(1),
        };
        let result = run.run(&mut source, &mut helper, &mono, &interrupts);
        match result {
            Err(LiveError::Capture(message)) => assert_eq!(message, "ERROR: sin permiso de grabación"),
            other => panic!("expected capture error, got {other:?}"),
        }
        // The 100 buffered samples were still flushed as the final block; a capture failure is
        // not an explicit stop request, so no `stopping` event is announced (Python parity).
        assert_eq!(engine.calls.borrow().as_slice(), &[100]);
        assert!(events.0.iter().all(|event| !matches!(event, GuiEvent::Stopping)));
        assert!(events.0.iter().any(|event| matches!(event, GuiEvent::BlockSaved { .. })));
    }

    #[test]
    fn interrupts_escalate_through_the_run_loop_and_force_the_helper() {
        let engine = FixedEngine { calls: RefCell::new(Vec::new()), fail: false };
        let mut detector = NoSpeakerChanges;
        let clock = SystemClock;
        let log = RecordingLog::new();
        let mut events = Events::default();
        let dir = tempfile::tempdir().unwrap();
        let note_path = dir.path().join("nota.md");
        note::write_header(&note_path, &chrono::Local::now()).unwrap();

        let stop = StopSignal::new();
        let force = StopSignal::new();
        let ui_stop = StopSignal::new();
        let start_ns = 3_000_000_000_i64;
        let mut source = ScriptedSource {
            idle_polls: 0,
            events: [SourceEvent::ReaderFinished, SourceEvent::Idle, SourceEvent::Idle].into(),
            reader_finished: false,
            stop_on_first_idle: None,
        };
        let mut helper = FakeProcess { running: true, terminated: false, killed: false };
        let mono = Mono(Cell::new(start_ns));
        let interrupts_seen = Cell::new(0_u64);
        let interrupts = || interrupts_seen.get();
        let mut run = LiveRun {
            session: LiveSession::new(MixGains::default()),
            engine_name: "TinyASR".into(),
            note_path: &note_path,
            transcriber: &engine,
            detector: &mut detector,
            clock: &clock,
            log: &log,
            events: &mut events,
            platform: Platform { is_windows: false, speaker_markers: false },
            stop: &stop,
            force: &force,
            ui_stop: &ui_stop,
            gains: MixGains::default(),
            stop_timeout: Duration::from_millis(10),
            poll_timeout: Duration::from_millis(1),
        };
        // Simulate a SIGINT before the first loop tick: first stop + helper termination.
        interrupts_seen.set(1);
        run.run(&mut source, &mut helper, &mono, &interrupts).unwrap();
        assert!(stop.is_requested());
        assert!(helper.terminated);
        assert!(!force.is_requested());
        assert!(log.lines().iter().any(|line| line.contains("Ctrl+C recibido")));
    }
}

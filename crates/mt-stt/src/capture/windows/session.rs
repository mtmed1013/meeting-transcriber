//! Live Windows session: a capture thread fills the window queue while this thread transcribes it
//! (`windows_audio_capture`, `windows_transcriber_loop` and `main_windows` in
//! `meeting_transcriber.py`).

use super::queue::{Drained, WindowReceiver, WindowSender, window_queue};
use super::reader::retry_delay_seconds;
use super::supervisor::CaptureError;
use crate::BLOCK_SECONDS;
use crate::clock::{LogSink, MonoClock, seconds};
use crate::protocol::GuiEvent;
use crate::session::{FlushDeps, FlushError, TimedBlock, TimedBlockAccumulator, flush_block_with, samples_seconds};
use crate::stop::StopSignal;
use chrono::TimeDelta;
use std::time::Duration;

/// Longest wait before restarting a failed capture, in seconds.
pub const MAX_RESTART_SECONDS: u64 = 10;
/// Wait for a window before checking for stop requests again.
pub const RECEIVE_TIMEOUT: Duration = Duration::from_millis(200);
/// Banner printed when live capture starts.
pub const LOG_CAPTURING_BANNER: &str =
    "🎙️ Capturando micrófono y audio del sistema... Ctrl+C para terminar";
/// Log when the user stops the meeting.
pub const LOG_STOPPING: &str = "\n🧠 Finalizando reunión; guardando todo el audio pendiente...";
/// User-facing prefix of capture errors.
pub const CAPTURE_ERROR_PREFIX: &str = "No se pudo capturar micrófono + loopback en Windows: ";
/// Error when the capture thread dies.
pub const ERROR_CAPTURE_PANICKED: &str = "la captura terminó de forma inesperada";

/// Restarts `capture` after transient failures until it ends or `stop` is requested. Only a
/// capture without any audio source stops the session. Returns the errors to show to the user.
pub fn capture_with_retries(
    mut capture: impl FnMut(&mut Vec<String>) -> Result<(), CaptureError>,
    stop: &StopSignal,
    wait: impl Fn(Duration),
    log: &dyn LogSink,
) -> Vec<String> {
    let mut errors = Vec::new();
    let mut failures = 0;
    while !stop.is_requested() {
        match capture(&mut errors) {
            Ok(()) => break,
            Err(error @ CaptureError::NoAudioSources(_)) => {
                errors.push(error.to_string());
                stop.request();
            }
            Err(CaptureError::Interrupted(reason)) => {
                failures += 1;
                let delay = retry_delay_seconds(failures, MAX_RESTART_SECONDS);
                log.log(&format!(
                    "⚠️ La captura de audio Windows se detuvo ({reason}); se reintenta en {delay}s"
                ));
                wait(Duration::from_secs(delay));
            }
        }
    }
    errors
}

/// Transcribes the queue in fixed blocks until the capture ends and every window was consumed.
/// The first time `stop_requested` is true it announces the stop and requests `stop`.
pub fn transcribe(
    input: &WindowReceiver,
    deps: &mut FlushDeps<'_>,
    mono: &dyn MonoClock,
    stop: &StopSignal,
    stop_requested: &dyn Fn() -> bool,
) -> Result<(), FlushError> {
    let wall_origin = deps.clock.now_local();
    let mono_origin_ns = mono.now_ns();
    let local_time = |at_ns: i64| wall_origin + TimeDelta::nanoseconds(at_ns - mono_origin_ns);
    let flush = |deps: &mut FlushDeps<'_>, block: TimedBlock| {
        flush_block_with(deps, block.samples, &|| input.queued_seconds(), Some(local_time(block.start_ns)))
    };
    let mut blocks = TimedBlockAccumulator::new();
    let mut progress = Progress::default();
    deps.log.log(&format!(
        "⏱️ Primer bloque: {BLOCK_SECONDS}s de audio recibido, más el tiempo de {}",
        deps.transcriber.name()
    ));
    loop {
        announce_stop(deps, stop, stop_requested)?;
        let window = match input.receive(RECEIVE_TIMEOUT) {
            Ok(Some(window)) => window,
            Ok(None) => continue,
            Err(Drained) => break,
        };
        for block in blocks.push(window.start_ns, &window.samples) {
            let audio_seconds = samples_seconds(block.samples.len());
            let started = deps.clock.now_monotonic();
            flush(deps, block)?;
            let elapsed = deps.clock.now_monotonic().saturating_duration_since(started);
            progress.add(audio_seconds, seconds(elapsed));
            if input.capture_finished() {
                deps.log.log(&progress.closing_line(input.queued_seconds()));
            }
        }
    }
    // The capture may have ended because of a stop requested after the last check.
    announce_stop(deps, stop, stop_requested)?;
    blocks.take_tail().map_or(Ok(()), |block| flush(deps, block))
}

/// Announces the user's stop once, unless the session is already stopping.
fn announce_stop(
    deps: &mut FlushDeps<'_>,
    stop: &StopSignal,
    stop_requested: &dyn Fn() -> bool,
) -> Result<(), FlushError> {
    if stop_requested() && stop.request() {
        deps.events.emit(&GuiEvent::Stopping)?;
        deps.log.log(LOG_STOPPING);
    }
    Ok(())
}

/// Transcription speed so far, used to estimate the closing time.
#[derive(Debug, Default)]
struct Progress {
    audio_seconds: f64,
    processing_seconds: f64,
}

impl Progress {
    fn add(&mut self, audio_seconds: f64, processing_seconds: f64) {
        self.audio_seconds += audio_seconds;
        self.processing_seconds += processing_seconds;
    }

    fn closing_line(&self, pending_seconds: f64) -> String {
        let estimate = pending_seconds * self.processing_seconds / self.audio_seconds;
        format!("💾 Cierre: quedan {pending_seconds:.1}s de audio; espera aproximada {estimate:.0}s")
    }
}

/// Requests the stop when dropped. The scope waits for the capture even if the engine panics.
struct RequestOnDrop<'a>(&'a StopSignal);

impl Drop for RequestOnDrop<'_> {
    fn drop(&mut self) {
        self.0.request();
    }
}

/// Runs `capture` on its own thread and transcribes its windows on this one. `capture` must
/// return soon after `stop` is requested. Returns the capture errors.
pub fn run_session(
    capture: impl FnOnce(WindowSender) -> Vec<String> + Send,
    deps: &mut FlushDeps<'_>,
    mono: &dyn MonoClock,
    stop: &StopSignal,
    stop_requested: &dyn Fn() -> bool,
) -> Result<Vec<String>, FlushError> {
    let (output, input) = window_queue();
    std::thread::scope(|scope| {
        let capture = scope.spawn(move || capture(output));
        let stop_capture = RequestOnDrop(stop);
        let result = transcribe(&input, deps, mono, stop, stop_requested);
        drop(stop_capture);
        let errors = capture.join().unwrap_or_else(|_| vec![ERROR_CAPTURE_PANICKED.to_string()]);
        result.map(|()| errors)
    })
}

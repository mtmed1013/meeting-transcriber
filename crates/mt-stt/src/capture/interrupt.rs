//! macOS shutdown state machine ported from `_handle_macos_interrupt`,
//! `_macos_shutdown_progress_loop` and the preflight checks in `meeting_transcriber.py`.

use crate::capture::mixer::{GRACEFUL_STOP_SECONDS, SHUTDOWN_PROGRESS_SECONDS};
use crate::clock::LogSink;
use crate::stop::StopSignal;

/// Log when the first stop request arrives (Ctrl+C or the GUI STOP line).
pub const LOG_STOP_RECEIVED: &str =
    "\n🧠 Ctrl+C recibido; deteniendo captura y guardando el audio pendiente...";
/// Log when a stop arrives after everything was already saved.
pub const LOG_ALREADY_SAVED: &str = "✅ La reunión ya terminó de guardarse";
/// Log when capture already finished and the queue is being drained.
pub const LOG_CAPTURE_STOPPED: &str =
    "⏳ Captura detenida; se está vaciando la cola y guardando el texto final";
/// Log when a forced shutdown is already in progress.
pub const LOG_ACCELERATED_WAIT: &str =
    "⏳ Cierre acelerado; esperando que se transcriba el audio ya recibido";
/// Log when the progress loop reports pending audio while the capture still closes.
pub const LOG_PROGRESS_STOPPING_PREFIX: &str = "⏳ Cierre macOS: deteniendo el capturador; ";
/// Log when the progress loop reports pending audio while draining.
pub const LOG_PROGRESS_DRAINING_PREFIX: &str = "⏳ Cierre macOS: vaciando audio; ";
/// Separator used by the progress/force messages.
pub const PROGRESS_ELAPSED_SUFFIX: &str = "s transcurridos; audio pendiente≈";

/// Shutdown phases mirrored from the Python `shutdown_state["phase"]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShutdownPhase {
    /// Normal capture.
    Capturing,
    /// Stop requested; the capture helper is closing.
    StoppingCapture,
    /// A block is being transcribed during shutdown.
    Transcribing,
    /// Capture done; remaining audio is being drained/transcribed.
    DrainingAudio,
    /// Everything was saved.
    Complete,
}

/// Observable shutdown state shared by the interrupt handler and the progress loop.
#[derive(Debug, Clone, PartialEq)]
pub struct ShutdownState {
    pub phase: ShutdownPhase,
    pub requested_at: f64,
    pub inference_started_at: Option<f64>,
    pub current_block_seconds: f64,
    pub buffered_audio_seconds: f64,
    /// Captured audio still queued ahead of the current block.
    pub queued_audio_seconds: f64,
    pub next_progress_at: f64,
    pub capture_done_reported: bool,
}

impl Default for ShutdownState {
    fn default() -> Self {
        Self {
            phase: ShutdownPhase::Capturing,
            requested_at: 0.0,
            inference_started_at: None,
            current_block_seconds: 0.0,
            buffered_audio_seconds: 0.0,
            queued_audio_seconds: 0.0,
            next_progress_at: 0.0,
            capture_done_reported: false,
        }
    }
}

/// Handles one stop/interrupt request. `now` is monotonic seconds. Returns true when this call
/// requested the stop (first stop), mirroring `_handle_macos_interrupt`.
pub fn handle_macos_interrupt(
    now: f64,
    stop: &StopSignal,
    force: &StopSignal,
    capture_done: bool,
    state: &mut ShutdownState,
    engine_name: &str,
    log: &dyn LogSink,
) -> bool {
    if !stop.is_requested() {
        state.phase = ShutdownPhase::StoppingCapture;
        state.requested_at = now;
        state.next_progress_at = now + SHUTDOWN_PROGRESS_SECONDS as f64;
        log.log(LOG_STOP_RECEIVED);
        stop.request();
        return true;
    }
    if state.phase == ShutdownPhase::Complete {
        log.log(LOG_ALREADY_SAVED);
        return false;
    }
    if let Some(started) = state.inference_started_at {
        let elapsed = now - started;
        if !capture_done && !force.is_requested() {
            force.request();
            log.log(&format!(
                "⏩ Segunda interrupción: se acelerará la captura; {engine_name} terminará el bloque actual (lleva {elapsed:.0}s) para no perderlo."
            ));
        } else {
            log.log(&format!(
                "🧠 {engine_name} sigue transcribiendo (lleva {elapsed:.0}s); no se interrumpe para conservar ese texto."
            ));
        }
        return false;
    }
    if capture_done {
        log.log(LOG_CAPTURE_STOPPED);
    } else if !force.is_requested() {
        force.request();
        log.log(
            "⏩ Segunda interrupción: se detendrá el capturador macOS ahora; el audio que ya llegó se conservará y transcribirá.",
        );
    } else {
        log.log(LOG_ACCELERATED_WAIT);
    }
    false
}

/// One tick of the shutdown progress loop. Returns true when this tick forced the capture close.
pub fn shutdown_progress_tick(
    now: f64,
    stop: &StopSignal,
    force: &StopSignal,
    capture_done: bool,
    state: &mut ShutdownState,
    engine_name: &str,
    log: &dyn LogSink,
) -> bool {
    if !stop.is_requested() || state.phase == ShutdownPhase::Complete {
        return false;
    }
    if now < state.next_progress_at {
        return false;
    }
    let mut forced = false;
    let shutdown_elapsed = now - state.requested_at;
    if !capture_done
        && shutdown_elapsed >= GRACEFUL_STOP_SECONDS as f64
        && !force.is_requested()
    {
        force.request();
        log.log(crate::capture::mixer::LOG_FORCE_ON_SHUTDOWN_GRACE);
        forced = true;
    }
    let queued_seconds = state.queued_audio_seconds;
    let pending = queued_seconds + state.buffered_audio_seconds;
    if let Some(started) = state.inference_started_at {
        log.log(&format!(
            "⏳ {engine_name} sigue transcribiendo un bloque de {:.1}s; lleva {:.0}s; audio adicional pendiente≈{queued_seconds:.1}s",
            state.current_block_seconds,
            now - started
        ));
    } else if !capture_done {
        log.log(&format!(
            "{LOG_PROGRESS_STOPPING_PREFIX}{shutdown_elapsed:.0}{PROGRESS_ELAPSED_SUFFIX}{pending:.1}s"
        ));
    } else {
        log.log(&format!(
            "{LOG_PROGRESS_DRAINING_PREFIX}{shutdown_elapsed:.0}{PROGRESS_ELAPSED_SUFFIX}{pending:.1}s"
        ));
    }
    state.next_progress_at = now + SHUTDOWN_PROGRESS_SECONDS as f64;
    forced
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::RecordingLog;

    #[test]
    fn first_stop_enters_stopping_capture_and_logs_ctrl_c() {
        let stop = StopSignal::new();
        let force = StopSignal::new();
        let mut state = ShutdownState::default();
        let log = RecordingLog::new();
        let requested = handle_macos_interrupt(10.0, &stop, &force, false, &mut state, "TinyASR", &log);
        assert!(requested);
        assert!(stop.is_requested());
        assert!(!force.is_requested());
        assert_eq!(state.phase, ShutdownPhase::StoppingCapture);
        assert_eq!(state.requested_at, 10.0);
        assert_eq!(state.next_progress_at, 13.0);
        assert_eq!(log.lines(), vec![LOG_STOP_RECEIVED.to_string()]);
    }

    #[test]
    fn repeated_interrupt_escalates_to_force_but_preserves_transcription() {
        let stop = StopSignal::new();
        let force = StopSignal::new();
        let mut state = ShutdownState::default();
        let log = RecordingLog::new();
        handle_macos_interrupt(10.0, &stop, &force, false, &mut state, "TinyASR", &log);
        handle_macos_interrupt(11.0, &stop, &force, false, &mut state, "TinyASR", &log);
        assert!(force.is_requested());
        assert!(log.lines().iter().any(|line| line.contains("Segunda interrupción")));

        // While a block is being transcribed the capture is not interrupted.
        let force2 = StopSignal::new();
        let mut transcribing = ShutdownState {
            phase: ShutdownPhase::Transcribing,
            inference_started_at: Some(100.0),
            ..ShutdownState::default()
        };
        let stop2 = StopSignal::new();
        stop2.request();
        let log2 = RecordingLog::new();
        handle_macos_interrupt(102.0, &stop2, &force2, true, &mut transcribing, "TinyASR", &log2);
        assert!(!force2.is_requested());
        let text = log2.lines().join("\n");
        assert!(text.contains("no se interrumpe"));
        assert!(text.contains("2s"));
    }

    #[test]
    fn complete_session_reports_it_is_already_saved() {
        let stop = StopSignal::new();
        stop.request();
        let force = StopSignal::new();
        let mut state = ShutdownState { phase: ShutdownPhase::Complete, ..ShutdownState::default() };
        let log = RecordingLog::new();
        handle_macos_interrupt(5.0, &stop, &force, true, &mut state, "TinyASR", &log);
        assert_eq!(log.lines(), vec![LOG_ALREADY_SAVED.to_string()]);
    }

    #[test]
    fn shutdown_progress_reports_capture_wait_inference_and_gap_force() {
        let stop = StopSignal::new();
        stop.request();
        let force = StopSignal::new();

        // Waiting for the capture helper (4 s elapsed, 2 s buffered).
        let mut state = ShutdownState {
            phase: ShutdownPhase::StoppingCapture,
            requested_at: 100.0,
            buffered_audio_seconds: 2.0,
            ..ShutdownState::default()
        };
        let log = RecordingLog::new();
        shutdown_progress_tick(104.0, &stop, &force, false, &mut state, "TinyASR", &log);
        let text = log.lines().join("\n");
        assert!(text.contains("deteniendo el capturador"));
        assert!(text.contains("audio pendiente≈2.0s"));
        assert_eq!(state.next_progress_at, 107.0);

        // Inference in progress.
        let stop2 = StopSignal::new();
        stop2.request();
        let force2 = StopSignal::new();
        let mut transcribing = ShutdownState {
            phase: ShutdownPhase::Transcribing,
            requested_at: 100.0,
            inference_started_at: Some(103.0),
            current_block_seconds: 5.6,
            next_progress_at: 0.0,
            ..ShutdownState::default()
        };
        let log2 = RecordingLog::new();
        shutdown_progress_tick(106.0, &stop2, &force2, false, &mut transcribing, "Cactus Whistle", &log2);
        let text = log2.lines().join("\n");
        assert!(text.contains("Cactus Whistle sigue transcribiendo un bloque de 5.6s"));
        assert!(text.contains("lleva 3s"));

        // Capture never closed within the grace period: force it.
        let stop3 = StopSignal::new();
        stop3.request();
        let force3 = StopSignal::new();
        let mut stuck = ShutdownState {
            phase: ShutdownPhase::StoppingCapture,
            requested_at: 100.0,
            next_progress_at: 0.0,
            ..ShutdownState::default()
        };
        let log3 = RecordingLog::new();
        shutdown_progress_tick(111.0, &stop3, &force3, false, &mut stuck, "TinyASR", &log3);
        assert!(force3.is_requested());
        assert!(log3.lines().iter().any(|line| line.contains("se fuerza el cierre del capturador")));
    }

    #[test]
    fn progress_tick_is_throttled_and_ignored_before_stop() {
        let stop = StopSignal::new();
        let force = StopSignal::new();
        let mut state = ShutdownState::default();
        let log = RecordingLog::new();
        assert!(!shutdown_progress_tick(200.0, &stop, &force, false, &mut state, "TinyASR", &log));
        assert!(log.lines().is_empty());
        stop.request();
        state.next_progress_at = 50.0;
        assert!(!shutdown_progress_tick(49.0, &stop, &force, true, &mut state, "TinyASR", &log));
        assert!(log.lines().is_empty());
        shutdown_progress_tick(50.0, &stop, &force, true, &mut state, "TinyASR", &log);
        assert_eq!(log.lines().len(), 1);
    }
}

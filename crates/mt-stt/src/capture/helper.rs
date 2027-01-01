//! macOS helper process glue: stderr line parsing, helper path resolution and graceful stop.

use crate::capture::mixer::{LOG_FORCE_IMMEDIATE, LOG_FORCE_ON_TIMEOUT, PROCESS_STOP_TIMEOUT_SECS};
use crate::clock::LogSink;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use crate::stop::StopSignal;
use std::time::{Duration, Instant};

/// Helper location relative to the repository root (used only as a development default).
pub const HELPER_RELATIVE_PATH: &str =
    "macos/.build/MeetingTranscriberAudio.app/Contents/MacOS/MeetingTranscriberAudio";
/// Error when the helper binary is missing (mirrors the Python message).
pub const LOG_HELPER_MISSING: &str =
    "No existe el capturador macOS. Ejecuta macos/build_audio_capture.sh para compilarlo.";
/// Status line printed by the helper when ScreenCaptureKit starts.
pub const STDERR_READY: &str = "MEETING_AUDIO_READY";
/// Status line printed when the native microphone capture is enabled.
pub const STDERR_MIC_ENABLED: &str = "MEETING_AUDIO_MIC_ENABLED";
/// Status line printed when the first microphone packets arrive.
pub const STDERR_MIC_READY: &str = "MEETING_AUDIO_MIC_READY";
/// Status line printed when the first system packets arrive.
pub const STDERR_SAMPLE_READY: &str = "MEETING_AUDIO_SAMPLE_READY";
/// Prefix of helper error lines.
pub const STDERR_ERROR_PREFIX: &str = "ERROR:";

/// Human log lines emitted for helper status lines.
pub const LOG_CAPTURE_STARTED: &str = "🔊 Captura de ScreenCaptureKit iniciada";
pub const LOG_NATIVE_MIC_ENABLED: &str = "🎤 Captura nativa del micrófono macOS habilitada";
pub const LOG_MIC_PACKETS_READY: &str = "🎤 Llegaron paquetes iniciales del micrófono macOS";
pub const LOG_SYSTEM_PACKETS_READY: &str = "🔊 Llegaron paquetes iniciales del sistema macOS";
/// Prefix for unrecognized helper stderr lines.
pub const LOG_UNKNOWN_PREFIX: &str = "macOS audio: ";

/// Parsed helper stderr line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StderrLine {
    /// Nothing to log (blank line).
    Ignore,
    /// Human-readable log line.
    Log(String),
    /// Fatal helper error (payload is the full original line, like Python's `RuntimeError(line)`).
    Error(String),
}

/// Maps one raw helper stderr line to its effect (pure).
pub fn parse_stderr_line(line: &str) -> StderrLine {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return StderrLine::Ignore;
    }
    let message = match trimmed {
        STDERR_READY => LOG_CAPTURE_STARTED,
        STDERR_MIC_ENABLED => LOG_NATIVE_MIC_ENABLED,
        STDERR_MIC_READY => LOG_MIC_PACKETS_READY,
        STDERR_SAMPLE_READY => LOG_SYSTEM_PACKETS_READY,
        other if other.starts_with(STDERR_ERROR_PREFIX) => {
            return StderrLine::Error(other.to_string())
        }
        other => return StderrLine::Log(format!("{LOG_UNKNOWN_PREFIX}{other}")),
    };
    StderrLine::Log(message.to_string())
}

/// Resolves the helper path: explicit CLI flag, then `MAC_AUDIO_HELPER`, then the development
/// default under the models directory's repository.
pub fn resolve_helper_path(
    cli_override: Option<&Path>,
    env_override: Option<&Path>,
    models_dir: &Path,
) -> PathBuf {
    if let Some(path) = cli_override {
        return path.to_path_buf();
    }
    if let Some(path) = env_override {
        return path.to_path_buf();
    }
    let repository_root = models_dir
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| models_dir.to_path_buf());
    repository_root.join(HELPER_RELATIVE_PATH)
}

/// Child-process operations used by [`stop_process`], injectable for tests.
pub trait HelperProcess {
    /// Exit code when the process already ended.
    fn poll(&mut self) -> Option<i32>;
    /// Sends a graceful termination request.
    fn terminate(&mut self);
    /// Kills the process immediately.
    fn kill(&mut self);
    /// Waits up to `timeout` for the process to exit, returning its exit code.
    fn wait_timeout(&mut self, timeout: Duration) -> Option<i32>;
}

/// Real child process wrapper.
#[derive(Debug)]
pub struct ChildProcess {
    pub child: Child,
}

impl HelperProcess for ChildProcess {
    fn poll(&mut self) -> Option<i32> {
        match self.child.try_wait() {
            Ok(Some(status)) => Some(status.code().unwrap_or(-1)),
            _ => None,
        }
    }

    /// SIGTERM on Unix, so the helper can flush its last packets (`Child::kill` is SIGKILL).
    fn terminate(&mut self) {
        #[cfg(unix)]
        if self.poll().is_none() {
            // SAFETY: the child is not reaped yet, so its pid still belongs to it.
            unsafe {
                libc::kill(self.child.id() as libc::pid_t, libc::SIGTERM);
            }
        }
        #[cfg(not(unix))]
        self.kill();
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
    }

    fn wait_timeout(&mut self, timeout: Duration) -> Option<i32> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(code) = self.poll() {
                return Some(code);
            }
            if Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

/// Default wait before forcing the helper closed.
pub const DEFAULT_STOP_TIMEOUT: Duration = Duration::from_secs(PROCESS_STOP_TIMEOUT_SECS);
/// Default poll interval while waiting for the helper to exit.
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Stops the helper: immediate kill when `force`, otherwise terminate then kill after the timeout.
/// Printable logs mirror `_stop_mac_audio_process` in `meeting_transcriber.py`.
pub fn stop_process(
    process: &mut dyn HelperProcess,
    force: bool,
    force_signal: &StopSignal,
    timeout: Duration,
    poll_interval: Duration,
    log: &dyn LogSink,
) {
    if process.poll().is_some() {
        return;
    }
    if force {
        process.kill();
    } else {
        process.terminate();
        let deadline = Instant::now() + timeout;
        while process.poll().is_none() && Instant::now() < deadline {
            if force_signal.is_requested() {
                log.log(LOG_FORCE_IMMEDIATE);
                process.kill();
                break;
            }
            if !poll_interval.is_zero() {
                std::thread::sleep(poll_interval);
            }
        }
        if process.poll().is_none() {
            log.log(LOG_FORCE_ON_TIMEOUT);
            force_signal.request();
            process.kill();
        }
    }
    let _ = process.wait_timeout(timeout);
}

/// Spawned helper child with piped stdout/stderr.
#[derive(Debug)]
pub struct HelperHandle {
    pub child: Child,
}

/// Spawns the helper binary with piped stdout/stderr and no stdin. Unix helpers get their own
/// process group so the terminal's Ctrl+C reaches the worker, not the recorder.
pub fn spawn_helper(path: &Path) -> Result<HelperHandle, std::io::Error> {
    let mut command = Command::new(path);
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let child = command.spawn()?;
    Ok(HelperHandle { child })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::RecordingLog;
    use crate::stop::StopSignal;

    #[test]
    fn known_status_lines_map_to_their_logs() {
        assert_eq!(parse_stderr_line("MEETING_AUDIO_READY"), StderrLine::Log(LOG_CAPTURE_STARTED.to_string()));
        assert_eq!(parse_stderr_line("  MEETING_AUDIO_MIC_ENABLED "), StderrLine::Log(LOG_NATIVE_MIC_ENABLED.to_string()));
        assert_eq!(parse_stderr_line("MEETING_AUDIO_MIC_READY"), StderrLine::Log(LOG_MIC_PACKETS_READY.to_string()));
        assert_eq!(parse_stderr_line("MEETING_AUDIO_SAMPLE_READY"), StderrLine::Log(LOG_SYSTEM_PACKETS_READY.to_string()));
    }

    #[test]
    fn error_lines_keep_the_full_line() {
        assert_eq!(parse_stderr_line("ERROR: sin permiso"), StderrLine::Error("ERROR: sin permiso".to_string()));
    }

    #[test]
    fn unknown_lines_are_prefixed_and_blanks_ignored() {
        assert_eq!(parse_stderr_line("hola"), StderrLine::Log("macOS audio: hola".to_string()));
        assert_eq!(parse_stderr_line("   "), StderrLine::Ignore);
    }

    #[test]
    fn helper_path_resolution_prefers_cli_then_env_then_repo_default() {
        let models = Path::new("/repo/models");
        assert_eq!(
            resolve_helper_path(Some(Path::new("/cli/helper")), Some(Path::new("/env/helper")), models),
            PathBuf::from("/cli/helper")
        );
        assert_eq!(
            resolve_helper_path(None, Some(Path::new("/env/helper")), models),
            PathBuf::from("/env/helper")
        );
        assert_eq!(
            resolve_helper_path(None, None, models),
            PathBuf::from("/repo").join(HELPER_RELATIVE_PATH)
        );
    }

    #[cfg(unix)]
    #[test]
    fn terminate_sends_sigterm_so_the_helper_can_clean_up() {
        use std::io::{BufRead, BufReader};
        let mut child = Command::new("/bin/sh")
            .args(["-c", "trap 'exit 7' TERM; echo ready; while :; do sleep 0.05; done"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap()).read_line(&mut line).unwrap();
        let mut process = ChildProcess { child };
        process.terminate();
        let code = process.wait_timeout(Duration::from_secs(5));
        process.kill();
        assert_eq!(code, Some(7), "the TERM trap must run");
    }

    /// Scripted process: `terminate` exits immediately unless `stubborn`.
    struct FakeProcess {
        running: bool,
        terminated: bool,
        killed: bool,
        waited_with: Option<Duration>,
        stubborn: bool,
    }

    impl FakeProcess {
        fn new() -> Self {
            Self { running: true, terminated: false, killed: false, waited_with: None, stubborn: false }
        }
    }

    impl HelperProcess for FakeProcess {
        fn poll(&mut self) -> Option<i32> {
            if self.running { None } else { Some(0) }
        }
        fn terminate(&mut self) {
            self.terminated = true;
            if !self.stubborn {
                self.running = false;
            }
        }
        fn kill(&mut self) {
            self.killed = true;
            self.running = false;
        }
        fn wait_timeout(&mut self, timeout: Duration) -> Option<i32> {
            self.waited_with = Some(timeout);
            self.poll()
        }
    }

    #[test]
    fn force_stop_kills_without_waiting_for_graceful_termination() {
        let mut process = FakeProcess::new();
        let force_flag = StopSignal::new();
        let log = RecordingLog::new();
        stop_process(&mut process, true, &force_flag, DEFAULT_STOP_TIMEOUT, Duration::ZERO, &log);
        assert!(process.killed);
        assert!(!process.terminated);
        assert_eq!(process.waited_with, Some(Duration::from_secs(PROCESS_STOP_TIMEOUT_SECS)));
    }

    #[test]
    fn graceful_stop_terminates_and_returns_when_the_process_exits() {
        let mut process = FakeProcess::new();
        let force_flag = StopSignal::new();
        let log = RecordingLog::new();
        stop_process(&mut process, false, &force_flag, Duration::from_secs(5), Duration::ZERO, &log);
        assert!(process.terminated);
        assert!(!process.killed);
        assert!(log.lines().is_empty());
    }

    #[test]
    fn unresponsive_process_is_forced_on_timeout() {
        let mut process = FakeProcess { stubborn: true, ..FakeProcess::new() };
        let force_flag = StopSignal::new();
        let log = RecordingLog::new();
        stop_process(&mut process, false, &force_flag, Duration::ZERO, Duration::ZERO, &log);
        assert!(process.killed);
        assert!(force_flag.is_requested());
        assert_eq!(log.lines(), vec![LOG_FORCE_ON_TIMEOUT.to_string()]);
    }

    #[test]
    fn force_flag_during_graceful_wait_kills_immediately_with_its_log() {
        let mut process = FakeProcess { stubborn: true, ..FakeProcess::new() };
        let force_flag = StopSignal::new();
        force_flag.request();
        let log = RecordingLog::new();
        stop_process(&mut process, false, &force_flag, Duration::from_secs(5), Duration::from_millis(1), &log);
        assert!(process.killed);
        assert!(log.lines().iter().any(|line| line == LOG_FORCE_IMMEDIATE));
    }
}

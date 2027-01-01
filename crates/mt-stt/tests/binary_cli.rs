//! Smoke tests of the `mt-stt-worker` binary: usage errors never emit GUI events.

use std::process::{Command, Stdio};

fn run_worker(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mt-stt-worker"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("spawn mt-stt-worker")
}

#[test]
fn both_device_modes_at_once_are_a_usage_error() {
    let output = run_worker(&["--check", "--list-devices"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--list-devices"));
}

#[cfg(not(windows))]
#[test]
fn listing_devices_without_wasapi_prints_the_error_as_json_and_exits_zero() {
    let output = run_worker(&["--list-devices"]);
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(stdout.lines().count(), 1);
    let listing: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(listing["microphones"], serde_json::json!([]));
    assert_eq!(listing["speakers"], serde_json::json!([]));
    let error = listing["error"].as_str().unwrap();
    assert!(!error.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains(error));
}

#[cfg(not(windows))]
#[test]
fn checking_devices_without_wasapi_fails() {
    let output = run_worker(&["--check"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("WASAPI"));
}

#[cfg(not(any(target_os = "macos", windows)))]
#[test]
fn without_wav_on_other_platforms_prints_usage_to_stderr_and_exits_two_with_no_events() {
    let output = run_worker(&["--gui-events"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty(), "no JSON events on stdout: {:?}", String::from_utf8_lossy(&output.stdout));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--wav"));
}

#[cfg(any(target_os = "macos", windows))]
#[test]
fn without_wav_attempts_live_capture_and_reports_startup_errors() {
    // No models dir -> the engine fails after the loading_engine event; no usage exit.
    let output = run_worker(&["--gui-events", "--models-dir", "/nonexistent-models", "--mac-audio-helper", "/nonexistent-helper"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let first: serde_json::Value = serde_json::from_str(stdout.lines().next().unwrap_or("{}")).unwrap_or_default();
    assert_eq!(first["event"], "loading_engine");
    let last: serde_json::Value = serde_json::from_str(stdout.lines().last().unwrap_or("{}")).unwrap_or_default();
    assert_eq!(last["event"], "error");
    assert!(!output.status.success());
}

#[test]
fn missing_wav_file_emits_error_event_and_exits_nonzero() {
    let output = run_worker(&["--gui-events", "--wav", "/nonexistent/none.wav", "--models-dir", "/nonexistent-models"]);
    assert!(!output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    let first: serde_json::Value = serde_json::from_str(stdout.lines().next().unwrap_or("{}")).unwrap_or_default();
    assert_eq!(first["event"], "loading_engine");
    let last: serde_json::Value = serde_json::from_str(stdout.lines().last().unwrap_or("{}")).unwrap_or_default();
    assert_eq!(last["event"], "error");
}

/// Runs the worker with a clean engine environment plus `vars`, writing the note into a temp dir.
fn run_worker_with_engine(args: &[&str], vars: &[(&str, &str)]) -> std::process::Output {
    let dir = tempfile::tempdir().unwrap();
    let note = dir.path().join("note.md");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mt-stt-worker"));
    for name in ["TRANSCRIPTION_ENGINE", "TRANSCRIPTION_LANGUAGE", "WHISPER_LANGUAGE", "WHISPER_MODEL", "WINDOWS_WHISPER_MODEL", "MT_MODELS_DIR"] {
        command.env_remove(name);
    }
    command.env("MT_OUTPUT_FILE", &note).envs(vars.iter().copied());
    command.args(args).stdin(Stdio::null()).output().expect("spawn mt-stt-worker")
}

fn json_lines(output: &std::process::Output) -> Vec<serde_json::Value> {
    String::from_utf8_lossy(&output.stdout).lines().map(|line| serde_json::from_str(line).unwrap()).collect()
}

const MISSING_WAV: [&str; 5] = ["--gui-events", "--wav", "/nonexistent/none.wav", "--models-dir", "/nonexistent-models"];

#[test]
fn explicit_whisper_engine_is_announced_with_its_size_and_never_falls_back() {
    let output = run_worker_with_engine(&MISSING_WAV, &[("TRANSCRIPTION_ENGINE", "whisper"), ("WHISPER_MODEL", "base"), ("WINDOWS_WHISPER_MODEL", "base")]);
    let events = json_lines(&output);
    assert_eq!(events[0], serde_json::json!({"event": "loading_engine", "engine": "Whisper base"}));
    let message = events.last().unwrap()["message"].as_str().unwrap().to_string();
    assert!(message.starts_with("No se encontró el modelo local de Whisper base:"), "{message}");
    assert!(message.contains("base-encoder.int8.onnx"), "{message}");
    assert!(!String::from_utf8_lossy(&output.stderr).contains("Intentando respaldo"));
    assert_eq!(output.status.code(), Some(1));
}

#[test]
fn invalid_engine_is_reported_before_loading() {
    let output = run_worker_with_engine(&MISSING_WAV, &[("TRANSCRIPTION_ENGINE", "parakeet")]);
    let events = json_lines(&output);
    assert_eq!(
        events,
        [serde_json::json!({"event": "error", "message": "TRANSCRIPTION_ENGINE debe ser auto, whisper, tinyasr o qwen3_asr."})]
    );
    assert_eq!(output.status.code(), Some(1));
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn auto_on_apple_silicon_falls_back_from_tinyasr_to_whisper_and_reports_both() {
    let output = run_worker_with_engine(&MISSING_WAV, &[]);
    let events = json_lines(&output);
    assert_eq!(events[0], serde_json::json!({"event": "loading_engine", "engine": "TinyASR"}));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("⚠️ TinyASR no pudo cargarse antes de iniciar ("), "{stderr}");
    assert!(stderr.contains("Intentando respaldo Whisper small."), "{stderr}");
    let message = events.last().unwrap()["message"].as_str().unwrap();
    assert!(message.starts_with("No se pudo cargar TinyASR ni los respaldos: TinyASR ("), "{message}");
    assert!(message.contains("; Whisper small (No se encontró el modelo local de Whisper small:"), "{message}");
    assert_eq!(output.status.code(), Some(1));
}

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

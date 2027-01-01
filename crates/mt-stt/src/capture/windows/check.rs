//! `--check`: records both sources for a while, without a model or a note, to compare their levels.

use super::devices::DeviceNames;
use super::reader::CaptureSettings;
use super::supervisor::CaptureError;
use crate::clock::LogSink;
use crate::config::DEFAULT_WINDOWS_BUFFER_SECONDS;
use std::time::Duration;

/// Length of the test capture: two level reports of 15 s plus one second.
pub const CHECK_DURATION: Duration = Duration::from_secs(31);
/// Instructions printed before the capture.
pub const CHECK_INSTRUCTIONS: [&str; 2] = [
    "Primeros 15s: habla por el micrófono. Siguientes 15s: reproduce una frase en Windows.",
    "Comprueba el pico de cada fuente. Esta prueba no guarda audio ni genera una nota.",
];

/// Runs `capture` once with the configured devices and the default buffer, printing the errors
/// of sources that could not start.
pub fn run_check(
    names: DeviceNames,
    capture: impl FnOnce(&CaptureSettings, Duration, &mut Vec<String>) -> Result<(), CaptureError>,
    log: &dyn LogSink,
) -> Result<(), CaptureError> {
    for line in CHECK_INSTRUCTIONS {
        log.log(line);
    }
    let settings = CaptureSettings { names, buffer_seconds: DEFAULT_WINDOWS_BUFFER_SECONDS };
    let mut errors = Vec::new();
    let result = capture(&settings, CHECK_DURATION, &mut errors);
    for error in errors {
        log.log(&format!("❌ {error}"));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::windows::supervisor::ERROR_NO_AUDIO;
    use crate::clock::RecordingLog;

    #[test]
    fn the_check_captures_the_configured_devices_and_prints_source_errors() {
        let log = RecordingLog::new();
        let names = DeviceNames { microphone: "Mic X".into(), speaker: "Alt Y".into() };
        let mut captured = None;
        let result = run_check(
            names.clone(),
            |settings, duration, errors| {
                captured = Some((settings.clone(), duration));
                errors.push("Captura loopback: COM".into());
                Ok(())
            },
            &log,
        );
        assert_eq!(result, Ok(()));
        assert_eq!(captured, Some((CaptureSettings { names, buffer_seconds: 1.0 }, Duration::from_secs(31))));
        assert_eq!(log.lines(), [CHECK_INSTRUCTIONS[0], CHECK_INSTRUCTIONS[1], "❌ Captura loopback: COM"]);
    }

    #[test]
    fn a_check_without_any_audio_fails() {
        let result = run_check(DeviceNames::default(), |_, _, _| Err(ERROR_NO_AUDIO), &RecordingLog::new());
        assert_eq!(result, Err(ERROR_NO_AUDIO));
    }
}

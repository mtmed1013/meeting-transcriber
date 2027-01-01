//! Command-line parsing for the `mt-stt-worker` binary. Pure over the argument list.

use std::path::PathBuf;

/// Flag that switches JSON events on (stdout) and moves human logs to stderr.
pub const GUI_EVENTS_FLAG: &str = "--gui-events";
/// Flag that starts a WAV smoke-test run; repeatable.
pub const WAV_FLAG: &str = "--wav";
/// Flag overriding the models directory for the smoke mode.
pub const MODELS_DIR_FLAG: &str = "--models-dir";
/// Flag overriding the macOS audio helper binary (`MAC_AUDIO_HELPER`).
pub const MAC_AUDIO_HELPER_FLAG: &str = "--mac-audio-helper";
/// Flag that prints the Windows audio devices as one JSON line.
pub const LIST_DEVICES_FLAG: &str = "--list-devices";
/// Flag that records both Windows sources for a while to check their levels.
pub const CHECK_FLAG: &str = "--check";
/// Error when both device modes are requested.
pub const ERROR_EXCLUSIVE_MODES: &str = "--check y --list-devices no se pueden usar a la vez";
/// Usage text printed when the worker has no usable input source.
pub const USAGE: &str = "Uso: mt-stt-worker [--gui-events] [--wav <archivo.wav> ...] [--models-dir <dir>] [--mac-audio-helper <ruta>]\n\
       mt-stt-worker --list-devices | --check\n\
Sin --wav, en macOS y Windows inicia la captura en vivo del sistema + micrófono (macOS 15+ para micrófono nativo).\n\
En otras plataformas usa --wav para probar el motor.\n\
--list-devices imprime en JSON los micrófonos y altavoces de Windows.\n\
--check captura 30 s de micrófono y loopback en Windows para comprobar los picos.";

/// Diagnostic modes that do not load an engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    List,
    Check,
}

/// Parsed invocation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Cli {
    pub gui_events: bool,
    pub wav_paths: Vec<PathBuf>,
    pub models_dir: Option<PathBuf>,
    pub mac_audio_helper: Option<PathBuf>,
    pub list_devices: bool,
    pub check: bool,
}

impl Cli {
    /// Requested device mode, if any. Both at once are a usage error.
    pub fn device_mode(&self) -> Result<Option<DeviceMode>, &'static str> {
        match (self.list_devices, self.check) {
            (true, true) => Err(ERROR_EXCLUSIVE_MODES),
            (true, false) => Ok(Some(DeviceMode::List)),
            (false, true) => Ok(Some(DeviceMode::Check)),
            (false, false) => Ok(None),
        }
    }
}

/// Parses `args` (without the program name). Unknown flags are ignored, like the Python worker.
pub fn parse<I, S>(args: I) -> Cli
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut cli = Cli::default();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_ref() {
            GUI_EVENTS_FLAG => cli.gui_events = true,
            LIST_DEVICES_FLAG => cli.list_devices = true,
            CHECK_FLAG => cli.check = true,
            WAV_FLAG => {
                if let Some(path) = iter.next() {
                    cli.wav_paths.push(PathBuf::from(path.as_ref()));
                }
            }
            MODELS_DIR_FLAG => {
                if let Some(dir) = iter.next() {
                    cli.models_dir = Some(PathBuf::from(dir.as_ref()));
                }
            }
            MAC_AUDIO_HELPER_FLAG => {
                if let Some(path) = iter.next() {
                    cli.mac_audio_helper = Some(PathBuf::from(path.as_ref()));
                }
            }
            _ => {}
        }
    }
    cli
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gui_events_flag_is_exact_match() {
        assert!(parse(["--gui-events"]).gui_events);
        assert!(!parse(["--gui-events-x"]).gui_events);
    }

    #[test]
    fn wav_paths_are_collected_in_order() {
        let cli = parse(["--wav", "a.wav", "--gui-events", "--wav", "b.wav"]);
        assert_eq!(cli.wav_paths, vec![PathBuf::from("a.wav"), PathBuf::from("b.wav")]);
        assert!(cli.gui_events);
    }

    #[test]
    fn device_modes_are_parsed_and_exclusive() {
        assert_eq!(parse(["--list-devices"]).device_mode(), Ok(Some(DeviceMode::List)));
        assert_eq!(parse(["--check"]).device_mode(), Ok(Some(DeviceMode::Check)));
        assert_eq!(parse(["--gui-events"]).device_mode(), Ok(None));
        assert_eq!(parse(["--check", "--list-devices"]).device_mode(), Err(ERROR_EXCLUSIVE_MODES));
    }

    #[test]
    fn mac_audio_helper_is_parsed() {
        let cli = parse(["--mac-audio-helper", "/opt/helper"]);
        assert_eq!(cli.mac_audio_helper, Some(PathBuf::from("/opt/helper")));
    }

    #[test]
    fn models_dir_is_parsed_and_dangling_flags_are_ignored() {
        assert_eq!(parse(["--models-dir", "/m"]).models_dir, Some(PathBuf::from("/m")));
        let dangling = parse(["--wav"]);
        assert!(dangling.wav_paths.is_empty());
    }
}

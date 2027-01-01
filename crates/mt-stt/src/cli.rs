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
/// Usage text printed when the worker has no usable input source.
pub const USAGE: &str = "Uso: mt-stt-worker [--gui-events] [--wav <archivo.wav> ...] [--models-dir <dir>] [--mac-audio-helper <ruta>]\n\
Sin --wav, en macOS inicia la captura en vivo del sistema + micrófono (macOS 15+ para micrófono nativo).\n\
La captura en vivo de Windows llega en F3; en otras plataformas usa --wav para probar el motor.";

/// Parsed invocation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Cli {
    pub gui_events: bool,
    pub wav_paths: Vec<PathBuf>,
    pub models_dir: Option<PathBuf>,
    pub mac_audio_helper: Option<PathBuf>,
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

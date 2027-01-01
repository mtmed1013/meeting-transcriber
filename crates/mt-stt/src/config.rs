//! Worker configuration resolved from environment variables through injected lookups.

use crate::env::{EnvLookup, bool_or, float_or, string_or, trimmed};
use std::path::{Path, PathBuf};

/// Default Whisper / Windows Whisper model size.
pub const DEFAULT_WHISPER_MODEL: &str = "small";
/// Default engine selector.
pub const DEFAULT_ENGINE: &str = "auto";
/// Default language when no language variable is set.
pub const DEFAULT_LANGUAGE: &str = "es";
/// Language value meaning automatic detection.
pub const AUTO_LANGUAGE: &str = "auto";
/// Minimum Windows buffer, in seconds.
pub const MIN_WINDOWS_BUFFER_SECONDS: f64 = 0.2;
/// Default Windows buffer, in seconds.
pub const DEFAULT_WINDOWS_BUFFER_SECONDS: f64 = 1.0;
/// Default macOS system and microphone gain.
pub const DEFAULT_MAC_GAIN: f64 = 1.0;
/// Default-off speaker marker switch.
pub const DEFAULT_SPEAKER_MARKERS: bool = false;
/// Default-on Whisper VAD switch.
pub const DEFAULT_WHISPER_VAD_FILTER: bool = true;
/// Obsidian default folder on Windows, relative to the home directory.
pub const WINDOWS_OBSIDIAN_SUBDIR: &str = "Documents/Obsidian";
/// Obsidian default folder on non-Windows platforms, relative to the home directory.
pub const MAC_OBSIDIAN_SUBDIR: &str = "Library/Mobile Documents/iCloud~md~obsidian/Documents/Obsidian";
/// Name of the model directory inside the project root.
pub const MODELS_DIR_NAME: &str = "models";

/// Environment variable names read by the worker.
pub mod vars {
    pub const OBSIDIAN_DIR: &str = "OBSIDIAN_DIR";
    pub const TRANSCRIPTION_ENGINE: &str = "TRANSCRIPTION_ENGINE";
    pub const TRANSCRIPTION_LANGUAGE: &str = "TRANSCRIPTION_LANGUAGE";
    pub const WHISPER_LANGUAGE: &str = "WHISPER_LANGUAGE";
    pub const SPEAKER_MARKERS: &str = "SPEAKER_MARKERS";
    pub const WHISPER_MODEL: &str = "WHISPER_MODEL";
    pub const WINDOWS_WHISPER_MODEL: &str = "WINDOWS_WHISPER_MODEL";
    pub const WHISPER_VAD_FILTER: &str = "WHISPER_VAD_FILTER";
    pub const WINDOWS_MICROPHONE: &str = "WINDOWS_MICROPHONE";
    pub const WINDOWS_SPEAKER: &str = "WINDOWS_SPEAKER";
    pub const WINDOWS_BUFFER_SECONDS: &str = "WINDOWS_BUFFER_SECONDS";
    pub const MAC_SYSTEM_GAIN: &str = "MAC_SYSTEM_GAIN";
    pub const MAC_MICROPHONE_GAIN: &str = "MAC_MICROPHONE_GAIN";
    pub const MAC_AUDIO_HELPER: &str = "MAC_AUDIO_HELPER";
    pub const MT_MODELS_DIR: &str = "MT_MODELS_DIR";
    pub const MT_OUTPUT_FILE: &str = "MT_OUTPUT_FILE";
    pub const HOME: &str = "HOME";
    pub const USERPROFILE: &str = "USERPROFILE";
}

/// Resolved language: `None` means automatic detection.
pub fn language(env: EnvLookup<'_>) -> Option<String> {
    let raw = trimmed(env, vars::TRANSCRIPTION_LANGUAGE)
        .or_else(|| trimmed(env, vars::WHISPER_LANGUAGE))
        .unwrap_or_else(|| DEFAULT_LANGUAGE.to_string())
        .to_lowercase();
    if raw == AUTO_LANGUAGE { None } else { Some(raw) }
}

/// Windows buffer seconds: clamped to at least [`MIN_WINDOWS_BUFFER_SECONDS`].
pub fn windows_buffer_seconds(env: EnvLookup<'_>) -> f64 {
    float_or(env, vars::WINDOWS_BUFFER_SECONDS, DEFAULT_WINDOWS_BUFFER_SECONDS)
        .max(MIN_WINDOWS_BUFFER_SECONDS)
}

/// Explicit models directory override; `None` when unset or blank.
pub fn model_dir_override(env: EnvLookup<'_>) -> Option<PathBuf> {
    trimmed(env, vars::MT_MODELS_DIR).map(PathBuf::from)
}

/// Platform-dependent default Obsidian directory under `home`.
pub fn default_obsidian_dir(home: &Path, is_windows: bool) -> PathBuf {
    let subdir = if is_windows { WINDOWS_OBSIDIAN_SUBDIR } else { MAC_OBSIDIAN_SUBDIR };
    home.join(subdir)
}

/// Home directory from `HOME`, falling back to `USERPROFILE`.
pub fn home_dir(env: EnvLookup<'_>) -> PathBuf {
    trimmed(env, vars::HOME)
        .or_else(|| trimmed(env, vars::USERPROFILE))
        .map(PathBuf::from)
        .unwrap_or_default()
}

/// Obsidian directory: trimmed override or the platform default under `home`.
pub fn obsidian_dir(env: EnvLookup<'_>, home: &Path, is_windows: bool) -> PathBuf {
    trimmed(env, vars::OBSIDIAN_DIR)
        .map(PathBuf::from)
        .unwrap_or_else(|| default_obsidian_dir(home, is_windows))
}

/// Explicit note output path; blank values are ignored.
pub fn output_file_override(env: EnvLookup<'_>) -> Option<PathBuf> {
    trimmed(env, vars::MT_OUTPUT_FILE).map(PathBuf::from)
}

/// Full worker configuration, resolved once at startup.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkerConfig {
    pub engine: String,
    pub language: Option<String>,
    pub speaker_markers: bool,
    pub whisper_model: String,
    pub windows_whisper_model: String,
    pub whisper_vad_filter: bool,
    pub windows_microphone: String,
    pub windows_speaker: String,
    pub windows_buffer_seconds: f64,
    pub mac_system_gain: f64,
    pub mac_microphone_gain: f64,
    pub mac_audio_helper: Option<PathBuf>,
    pub obsidian_dir: PathBuf,
    pub models_dir_override: Option<PathBuf>,
    pub output_file_override: Option<PathBuf>,
}

impl WorkerConfig {
    /// Resolves every variable from `env`; `home` and `is_windows` are injected.
    pub fn from_env(env: EnvLookup<'_>, home: &Path, is_windows: bool) -> Self {
        Self {
            engine: string_or(env, vars::TRANSCRIPTION_ENGINE, DEFAULT_ENGINE),
            language: language(env),
            speaker_markers: bool_or(env, vars::SPEAKER_MARKERS, DEFAULT_SPEAKER_MARKERS),
            whisper_model: string_or(env, vars::WHISPER_MODEL, DEFAULT_WHISPER_MODEL),
            windows_whisper_model: string_or(env, vars::WINDOWS_WHISPER_MODEL, DEFAULT_WHISPER_MODEL),
            whisper_vad_filter: bool_or(env, vars::WHISPER_VAD_FILTER, DEFAULT_WHISPER_VAD_FILTER),
            windows_microphone: string_or(env, vars::WINDOWS_MICROPHONE, ""),
            windows_speaker: string_or(env, vars::WINDOWS_SPEAKER, ""),
            windows_buffer_seconds: windows_buffer_seconds(env),
            mac_system_gain: float_or(env, vars::MAC_SYSTEM_GAIN, DEFAULT_MAC_GAIN),
            mac_microphone_gain: float_or(env, vars::MAC_MICROPHONE_GAIN, DEFAULT_MAC_GAIN),
            mac_audio_helper: trimmed(env, vars::MAC_AUDIO_HELPER).map(PathBuf::from),
            obsidian_dir: obsidian_dir(env, home, is_windows),
            models_dir_override: model_dir_override(env),
            output_file_override: output_file_override(env),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::env::lookup_from as env_of;

    #[test]
    fn language_chain_prefers_transcription_then_whisper_then_es() {
        assert_eq!(language(&env_of(&[])), Some("es".into()));
        assert_eq!(language(&env_of(&[("WHISPER_LANGUAGE", " EN ")])), Some("en".into()));
        assert_eq!(
            language(&env_of(&[("TRANSCRIPTION_LANGUAGE", "En"), ("WHISPER_LANGUAGE", "es")])),
            Some("en".into())
        );
        assert_eq!(language(&env_of(&[("TRANSCRIPTION_LANGUAGE", "   ")])), Some("es".into()));
    }

    #[test]
    fn language_auto_maps_to_none() {
        assert_eq!(language(&env_of(&[("TRANSCRIPTION_LANGUAGE", " AUTO ")])), None);
        assert_eq!(language(&env_of(&[("WHISPER_LANGUAGE", "auto")])), None);
    }

    #[test]
    fn obsidian_defaults_are_platform_specific_with_injected_home() {
        let home = Path::new("/home/u");
        assert_eq!(
            obsidian_dir(&env_of(&[]), home, true),
            PathBuf::from("/home/u/Documents/Obsidian")
        );
        assert_eq!(
            obsidian_dir(&env_of(&[]), home, false),
            PathBuf::from("/home/u/Library/Mobile Documents/iCloud~md~obsidian/Documents/Obsidian")
        );
    }

    #[test]
    fn obsidian_override_is_trimmed_and_blank_falls_back() {
        let home = Path::new("/h");
        assert_eq!(
            obsidian_dir(&env_of(&[("OBSIDIAN_DIR", "  /vault  ")]), home, false),
            PathBuf::from("/vault")
        );
        assert_eq!(
            obsidian_dir(&env_of(&[("OBSIDIAN_DIR", "  ")]), home, true),
            PathBuf::from("/h/Documents/Obsidian")
        );
    }

    #[test]
    fn home_prefers_home_then_userprofile() {
        assert_eq!(home_dir(&env_of(&[("HOME", "/a"), ("USERPROFILE", "C:/b")])), PathBuf::from("/a"));
        assert_eq!(home_dir(&env_of(&[("USERPROFILE", "C:/b")])), PathBuf::from("C:/b"));
    }

    #[test]
    fn output_file_override_ignores_blank_and_trims() {
        assert_eq!(output_file_override(&env_of(&[("MT_OUTPUT_FILE", "   ")])), None);
        assert_eq!(
            output_file_override(&env_of(&[("MT_OUTPUT_FILE", " /tmp/x.md ")])),
            Some(PathBuf::from("/tmp/x.md"))
        );
    }

    #[test]
    fn model_dir_override_only_when_set() {
        assert_eq!(model_dir_override(&env_of(&[])), None);
        assert_eq!(model_dir_override(&env_of(&[("MT_MODELS_DIR", " ")])), None);
        assert_eq!(
            model_dir_override(&env_of(&[("MT_MODELS_DIR", " /m ")])),
            Some(PathBuf::from("/m"))
        );
    }

    #[test]
    fn windows_buffer_is_clamped_and_defaults() {
        assert_eq!(windows_buffer_seconds(&env_of(&[])), 1.0);
        assert_eq!(windows_buffer_seconds(&env_of(&[("WINDOWS_BUFFER_SECONDS", "0.05")])), 0.2);
        assert_eq!(windows_buffer_seconds(&env_of(&[("WINDOWS_BUFFER_SECONDS", "2.5")])), 2.5);
    }

    #[test]
    fn mac_audio_helper_override_is_trimmed_and_optional() {
        assert_eq!(
            WorkerConfig::from_env(&env_of(&[("MAC_AUDIO_HELPER", " /opt/helper ")]), Path::new("/h"), false)
                .mac_audio_helper,
            Some(PathBuf::from("/opt/helper"))
        );
        assert_eq!(WorkerConfig::from_env(&env_of(&[("MAC_AUDIO_HELPER", "   ")]), Path::new("/h"), false).mac_audio_helper, None);
    }

    #[test]
    fn from_env_applies_defaults() {
        let cfg = WorkerConfig::from_env(&env_of(&[]), Path::new("/h"), false);
        assert_eq!(cfg.engine, "auto");
        assert_eq!(cfg.language, Some("es".into()));
        assert!(!cfg.speaker_markers);
        assert!(cfg.whisper_vad_filter);
        assert_eq!(cfg.whisper_model, "small");
        assert_eq!(cfg.windows_whisper_model, "small");
        assert_eq!(cfg.mac_system_gain, 1.0);
        assert_eq!(cfg.mac_microphone_gain, 1.0);
        assert_eq!(cfg.windows_microphone, "");
        assert!(cfg.models_dir_override.is_none());
        assert!(cfg.output_file_override.is_none());
    }
}

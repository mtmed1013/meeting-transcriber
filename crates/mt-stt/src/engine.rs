//! Engine selection: pure resolution of `TRANSCRIPTION_ENGINE` per platform (mirrors Python
//! `resolve_engine`), display labels, and the factory that loads the resolved engine with the
//! `auto` fallback chain. Loading goes through [`EngineLoader`] so tests inject fakes.

use crate::clock::LogSink;
use crate::config::{AUTO_LANGUAGE, DEFAULT_ENGINE};
use crate::transcriber::{Transcriber, TranscriberError};
use crate::{qwen, tinyasr, whisper};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// `TRANSCRIPTION_ENGINE` values.
pub mod requested {
    pub const AUTO: &str = super::DEFAULT_ENGINE;
    pub const WHISPER: &str = "whisper";
    pub const TINYASR: &str = "tinyasr";
    pub const QWEN3_ASR: &str = "qwen3_asr";
    /// Legacy value kept for settings written before TinyASR replaced Cactus Whistle.
    pub const LEGACY_WHISTLE: &str = "whistle";
}

/// Local STT engines the worker can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineKind {
    Qwen3Asr,
    TinyAsr,
    Whisper,
}

/// Host facts that decide which engines exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EnginePlatform {
    pub windows_x64: bool,
    pub macos_arm64: bool,
    pub macos_x64: bool,
}

impl EnginePlatform {
    /// Platform this binary was compiled for.
    pub const fn host() -> Self {
        Self {
            windows_x64: cfg!(windows) && cfg!(target_arch = "x86_64"),
            macos_arm64: cfg!(target_os = "macos") && cfg!(target_arch = "aarch64"),
            macos_x64: cfg!(target_os = "macos") && cfg!(target_arch = "x86_64"),
        }
    }

    /// TinyASR ships for Windows x64 and macOS Apple Silicon.
    pub const fn supports_tinyasr(self) -> bool {
        self.windows_x64 || self.macos_arm64
    }

    /// Qwen3-ASR ships for Windows x64 and macOS (Apple Silicon and Intel).
    pub const fn supports_qwen3_asr(self) -> bool {
        self.windows_x64 || self.macos_arm64 || self.macos_x64
    }

    /// Qwen3-ASR is the `auto` choice only on Windows x64; on macOS it runs only when requested.
    pub const fn auto_prefers_qwen3_asr(self) -> bool {
        self.windows_x64
    }
}

/// Resolution errors. Messages are the user-facing Spanish ones of the Python worker.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum EngineError {
    #[error("TRANSCRIPTION_ENGINE debe ser auto, whisper, tinyasr o qwen3_asr.")]
    Invalid,
    #[error("Qwen3-ASR local está disponible en Windows x64 y macOS.")]
    QwenUnsupported,
    #[error("TinyASR local está disponible en Windows x64 y macOS Apple Silicon.")]
    TinyAsrUnsupported,
}

/// Trimmed, lowercased request; blank means `auto`. Pure.
pub fn normalize_request(requested: &str) -> String {
    let value = requested.trim().to_lowercase();
    if value.is_empty() { requested::AUTO.to_string() } else { value }
}

/// Whether the normalized request is `auto`. Pure.
pub fn is_auto(requested: &str) -> bool {
    normalize_request(requested) == requested::AUTO
}

/// Resolves `requested` for `platform`. `auto` picks Qwen3-ASR on Windows x64, TinyASR on macOS
/// Apple Silicon and Whisper elsewhere (macOS Intel included); explicit engines are validated
/// against the platform, so Qwen3-ASR can be chosen explicitly on any platform that ships it. Pure.
pub fn resolve_engine(requested: &str, platform: EnginePlatform) -> Result<EngineKind, EngineError> {
    let request = normalize_request(requested);
    let kind = match request.as_str() {
        requested::AUTO => return Ok(auto_order(platform)[0]),
        requested::WHISPER => EngineKind::Whisper,
        requested::TINYASR | requested::LEGACY_WHISTLE => EngineKind::TinyAsr,
        requested::QWEN3_ASR => EngineKind::Qwen3Asr,
        _ => return Err(EngineError::Invalid),
    };
    match kind {
        EngineKind::TinyAsr if !platform.supports_tinyasr() => Err(EngineError::TinyAsrUnsupported),
        EngineKind::Qwen3Asr if !platform.supports_qwen3_asr() => Err(EngineError::QwenUnsupported),
        _ => Ok(kind),
    }
}

/// Engines tried by `auto`, in order: Qwen3-ASR (Windows x64 only), TinyASR (where it ships),
/// Whisper. Never empty; Whisper is the universal last resort. Qwen3-ASR is deliberately absent
/// from the automatic fallback on macOS: it enters `auto` there only if the user asks for it
/// explicitly, so the macOS default stays TinyASR → Whisper. Pure.
pub fn auto_order(platform: EnginePlatform) -> Vec<EngineKind> {
    [
        (EngineKind::Qwen3Asr, platform.auto_prefers_qwen3_asr()),
        (EngineKind::TinyAsr, platform.supports_tinyasr()),
        (EngineKind::Whisper, true),
    ]
    .into_iter()
    .filter_map(|(kind, available)| available.then_some(kind))
    .collect()
}

/// Whisper size in use: the Windows setting on Windows, the general one elsewhere. Pure.
pub fn whisper_size<'a>(whisper_model: &'a str, windows_whisper_model: &'a str, is_windows: bool) -> &'a str {
    if is_windows { windows_whisper_model } else { whisper_model }
}

/// Display name of `kind`, identical to the loaded transcriber's `name()`. Pure.
pub fn engine_label(kind: EngineKind, whisper_size: &str) -> String {
    match kind {
        EngineKind::Qwen3Asr => qwen::ENGINE_NAME.to_string(),
        EngineKind::TinyAsr => tinyasr::ENGINE_NAME.to_string(),
        EngineKind::Whisper => whisper::engine_name(whisper_size),
    }
}

/// Warning logged before trying the next `auto` engine. Pure.
pub fn fallback_warning(failed: &str, reason: &str, next: &str) -> String {
    format!("⚠️ {failed} no pudo cargarse antes de iniciar ({reason}). Intentando respaldo {next}.")
}

/// Error when every `auto` engine failed; `attempts` holds `(label, reason)` in order. Pure.
pub fn all_failed_message(attempts: &[(String, String)]) -> String {
    let first = attempts.first().map(|(label, _)| label.as_str()).unwrap_or_default();
    let details = attempts
        .iter()
        .map(|(label, reason)| format!("{label} ({reason})"))
        .collect::<Vec<_>>()
        .join("; ");
    format!("No se pudo cargar {first} ni los respaldos: {details}. Revisa la instalación de los modelos.")
}

/// Loads one engine. The real implementation is [`ModelLoader`]; tests inject fakes.
pub trait EngineLoader {
    fn load(&self, kind: EngineKind) -> Result<Box<dyn Transcriber>, TranscriberError>;
}

/// What the factory needs from the settings.
#[derive(Debug, Clone, Copy)]
pub struct EngineRequest<'a> {
    /// Raw `TRANSCRIPTION_ENGINE` value.
    pub requested: &'a str,
    /// Whisper size for labels (see [`whisper_size`]).
    pub whisper_size: &'a str,
}

/// Loads the resolved engine. Only `auto` falls back through the rest of [`auto_order`], logging
/// one [`fallback_warning`] per failed attempt; an explicit engine reports its own error.
pub fn create_transcriber(
    request: EngineRequest<'_>,
    platform: EnginePlatform,
    loader: &dyn EngineLoader,
    log: &dyn LogSink,
) -> Result<(Box<dyn Transcriber>, EngineKind), String> {
    let resolved = resolve_engine(request.requested, platform).map_err(|error| error.to_string())?;
    if !is_auto(request.requested) {
        return loader.load(resolved).map(|transcriber| (transcriber, resolved)).map_err(|error| error.to_string());
    }
    let order = auto_order(platform);
    let mut attempts: Vec<(String, String)> = Vec::new();
    for (index, &kind) in order.iter().enumerate() {
        let label = engine_label(kind, request.whisper_size);
        match loader.load(kind) {
            Ok(transcriber) => return Ok((transcriber, kind)),
            Err(error) => {
                let reason = error.to_string();
                if let Some(&next) = order.get(index + 1) {
                    log.log(&fallback_warning(&label, &reason, &engine_label(next, request.whisper_size)));
                }
                attempts.push((label, reason));
            }
        }
    }
    Err(match attempts.as_slice() {
        [(_, reason)] => reason.clone(),
        _ => all_failed_message(&attempts),
    })
}

/// Loads engines from the model files under `models_dir`.
#[derive(Debug, Clone)]
pub struct ModelLoader {
    pub models_dir: PathBuf,
    /// Concrete language code (`es`, `en`, ...); `None` means automatic detection.
    pub language: Option<String>,
    pub parallelism: usize,
    pub whisper_size: String,
}

impl ModelLoader {
    fn models_dir(&self) -> &Path {
        &self.models_dir
    }
}

impl EngineLoader for ModelLoader {
    fn load(&self, kind: EngineKind) -> Result<Box<dyn Transcriber>, TranscriberError> {
        let language = self.language.as_deref().filter(|code| *code != AUTO_LANGUAGE);
        Ok(match kind {
            EngineKind::Qwen3Asr => {
                Box::new(qwen::Qwen3AsrTranscriber::load(self.models_dir(), language, self.parallelism)?)
            }
            EngineKind::TinyAsr => {
                Box::new(tinyasr::TinyAsrTranscriber::load(self.models_dir(), language, self.parallelism)?)
            }
            EngineKind::Whisper => Box::new(whisper::WhisperTranscriber::load(
                self.models_dir(),
                &self.whisper_size,
                language,
                self.parallelism,
            )?),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::RecordingLog;
    use std::cell::RefCell;
    use tempfile::tempdir;

    const WINDOWS_X64: EnginePlatform = EnginePlatform { windows_x64: true, macos_arm64: false, macos_x64: false };
    const MACOS_ARM64: EnginePlatform = EnginePlatform { windows_x64: false, macos_arm64: true, macos_x64: false };
    const MACOS_X64: EnginePlatform = EnginePlatform { windows_x64: false, macos_arm64: false, macos_x64: true };
    const OTHER: EnginePlatform = EnginePlatform { windows_x64: false, macos_arm64: false, macos_x64: false };

    #[test]
    fn auto_resolves_per_platform() {
        assert_eq!(resolve_engine("auto", WINDOWS_X64), Ok(EngineKind::Qwen3Asr));
        assert_eq!(resolve_engine("auto", MACOS_ARM64), Ok(EngineKind::TinyAsr));
        assert_eq!(resolve_engine("auto", MACOS_X64), Ok(EngineKind::Whisper));
        assert_eq!(resolve_engine("auto", OTHER), Ok(EngineKind::Whisper));
        assert_eq!(resolve_engine("  ", MACOS_ARM64), Ok(EngineKind::TinyAsr));
        assert_eq!(resolve_engine(" AUTO ", WINDOWS_X64), Ok(EngineKind::Qwen3Asr));
    }

    #[test]
    fn explicit_qwen3_asr_resolves_on_macos_arm64_and_x64() {
        assert_eq!(resolve_engine("qwen3_asr", MACOS_ARM64), Ok(EngineKind::Qwen3Asr));
        assert_eq!(resolve_engine("qwen3_asr", MACOS_X64), Ok(EngineKind::Qwen3Asr));
        assert_eq!(resolve_engine(" Qwen3_ASR ", MACOS_X64), Ok(EngineKind::Qwen3Asr));
    }

    #[test]
    fn explicit_tinyasr_stays_on_windows_x64_and_apple_silicon() {
        assert_eq!(resolve_engine("tinyasr", MACOS_X64), Err(EngineError::TinyAsrUnsupported));
        assert_eq!(resolve_engine("tinyasr", OTHER), Err(EngineError::TinyAsrUnsupported));
    }

    #[test]
    fn explicit_engines_resolve_where_they_ship() {
        for platform in [WINDOWS_X64, MACOS_ARM64, OTHER] {
            assert_eq!(resolve_engine("whisper", platform), Ok(EngineKind::Whisper));
        }
        assert_eq!(resolve_engine("tinyasr", WINDOWS_X64), Ok(EngineKind::TinyAsr));
        assert_eq!(resolve_engine("TinyASR", MACOS_ARM64), Ok(EngineKind::TinyAsr));
        assert_eq!(resolve_engine("qwen3_asr", WINDOWS_X64), Ok(EngineKind::Qwen3Asr));
    }

    #[test]
    fn legacy_whistle_is_an_alias_of_tinyasr() {
        assert_eq!(resolve_engine("whistle", WINDOWS_X64), Ok(EngineKind::TinyAsr));
        assert_eq!(resolve_engine("whistle", MACOS_ARM64), Ok(EngineKind::TinyAsr));
        assert_eq!(resolve_engine("whistle", MACOS_X64), Err(EngineError::TinyAsrUnsupported));
        assert_eq!(resolve_engine("whistle", OTHER), Err(EngineError::TinyAsrUnsupported));
    }

    #[test]
    fn unsupported_and_invalid_requests_have_python_messages() {
        let qwen = resolve_engine("qwen3_asr", OTHER).unwrap_err();
        assert_eq!(qwen.to_string(), "Qwen3-ASR local está disponible en Windows x64 y macOS.");
        assert_eq!(resolve_engine("qwen3_asr", OTHER), Err(EngineError::QwenUnsupported));
        let tiny = resolve_engine("tinyasr", OTHER).unwrap_err();
        assert_eq!(tiny.to_string(), "TinyASR local está disponible en Windows x64 y macOS Apple Silicon.");
        let invalid = resolve_engine("parakeet", WINDOWS_X64).unwrap_err();
        assert_eq!(invalid.to_string(), "TRANSCRIPTION_ENGINE debe ser auto, whisper, tinyasr o qwen3_asr.");
    }

    #[test]
    fn auto_order_starts_with_the_auto_choice_and_ends_with_whisper() {
        assert_eq!(auto_order(WINDOWS_X64), [EngineKind::Qwen3Asr, EngineKind::TinyAsr, EngineKind::Whisper]);
        assert_eq!(auto_order(MACOS_ARM64), [EngineKind::TinyAsr, EngineKind::Whisper]);
        assert_eq!(auto_order(MACOS_X64), [EngineKind::Whisper]);
        assert_eq!(auto_order(OTHER), [EngineKind::Whisper]);
    }

    #[test]
    fn qwen3_asr_is_never_a_silent_auto_fallback_on_macos() {
        assert!(!auto_order(MACOS_ARM64).contains(&EngineKind::Qwen3Asr));
        assert!(!auto_order(MACOS_X64).contains(&EngineKind::Qwen3Asr));
    }

    #[test]
    fn whisper_size_uses_the_windows_setting_only_on_windows() {
        assert_eq!(whisper_size("base", "medium", true), "medium");
        assert_eq!(whisper_size("base", "medium", false), "base");
    }

    #[test]
    fn labels_match_transcriber_names() {
        assert_eq!(engine_label(EngineKind::Qwen3Asr, "small"), "Qwen3-ASR 0.6B");
        assert_eq!(engine_label(EngineKind::TinyAsr, "small"), "TinyASR");
        assert_eq!(engine_label(EngineKind::Whisper, "small"), "Whisper small");
    }

    /// Transcriber double that only reports its name.
    struct Named(String);

    impl Transcriber for Named {
        fn name(&self) -> &str {
            &self.0
        }
        fn transcribe(&self, _audio: &[f32]) -> Result<String, TranscriberError> {
            Ok(String::new())
        }
    }

    /// Loader double: succeeds only for `working` engines and records every attempt.
    struct FakeLoader {
        working: Vec<EngineKind>,
        attempts: RefCell<Vec<EngineKind>>,
    }

    impl FakeLoader {
        fn new(working: &[EngineKind]) -> Self {
            Self { working: working.to_vec(), attempts: RefCell::new(Vec::new()) }
        }
        fn attempts(&self) -> Vec<EngineKind> {
            self.attempts.borrow().clone()
        }
    }

    fn missing(kind: EngineKind) -> TranscriberError {
        TranscriberError::ModelMissing {
            engine: engine_label(kind, "small"),
            path: PathBuf::from(format!("/m/{kind:?}")),
        }
    }

    impl EngineLoader for FakeLoader {
        fn load(&self, kind: EngineKind) -> Result<Box<dyn Transcriber>, TranscriberError> {
            self.attempts.borrow_mut().push(kind);
            if self.working.contains(&kind) {
                Ok(Box::new(Named(engine_label(kind, "small"))))
            } else {
                Err(missing(kind))
            }
        }
    }

    const SMALL_AUTO: EngineRequest<'static> = EngineRequest { requested: "auto", whisper_size: "small" };

    fn run(
        request: EngineRequest<'_>,
        platform: EnginePlatform,
        loader: &FakeLoader,
        log: &RecordingLog,
    ) -> Result<(String, EngineKind), String> {
        create_transcriber(request, platform, loader, log)
            .map(|(transcriber, kind)| (transcriber.name().to_string(), kind))
    }

    #[test]
    fn auto_loads_the_first_engine_without_warnings() {
        let loader = FakeLoader::new(&[EngineKind::Qwen3Asr, EngineKind::TinyAsr, EngineKind::Whisper]);
        let log = RecordingLog::new();
        assert_eq!(run(SMALL_AUTO, WINDOWS_X64, &loader, &log), Ok(("Qwen3-ASR 0.6B".into(), EngineKind::Qwen3Asr)));
        assert_eq!(loader.attempts(), [EngineKind::Qwen3Asr]);
        assert!(log.lines().is_empty());
    }

    #[test]
    fn auto_on_windows_falls_back_in_order_with_one_warning_per_failure() {
        let loader = FakeLoader::new(&[EngineKind::Whisper]);
        let log = RecordingLog::new();
        assert_eq!(run(SMALL_AUTO, WINDOWS_X64, &loader, &log), Ok(("Whisper small".into(), EngineKind::Whisper)));
        assert_eq!(loader.attempts(), [EngineKind::Qwen3Asr, EngineKind::TinyAsr, EngineKind::Whisper]);
        assert_eq!(
            log.lines(),
            [
                format!(
                    "⚠️ Qwen3-ASR 0.6B no pudo cargarse antes de iniciar ({}). Intentando respaldo TinyASR.",
                    missing(EngineKind::Qwen3Asr)
                ),
                format!(
                    "⚠️ TinyASR no pudo cargarse antes de iniciar ({}). Intentando respaldo Whisper small.",
                    missing(EngineKind::TinyAsr)
                ),
            ]
        );
    }

    #[test]
    fn auto_on_macos_skips_qwen_and_falls_back_to_whisper() {
        let loader = FakeLoader::new(&[EngineKind::Whisper]);
        let log = RecordingLog::new();
        let request = EngineRequest { requested: "auto", whisper_size: "base" };
        assert_eq!(run(request, MACOS_ARM64, &loader, &log).map(|(_, kind)| kind), Ok(EngineKind::Whisper));
        assert_eq!(loader.attempts(), [EngineKind::TinyAsr, EngineKind::Whisper]);
        assert_eq!(log.lines().len(), 1);
        assert!(log.lines()[0].ends_with("Intentando respaldo Whisper base."), "{:?}", log.lines());
    }

    #[test]
    fn auto_reports_every_attempt_when_all_engines_fail() {
        let loader = FakeLoader::new(&[]);
        let log = RecordingLog::new();
        let error = run(SMALL_AUTO, WINDOWS_X64, &loader, &log).unwrap_err();
        assert_eq!(
            error,
            format!(
                "No se pudo cargar Qwen3-ASR 0.6B ni los respaldos: Qwen3-ASR 0.6B ({}); TinyASR ({}); Whisper small ({}). Revisa la instalación de los modelos.",
                missing(EngineKind::Qwen3Asr),
                missing(EngineKind::TinyAsr),
                missing(EngineKind::Whisper)
            )
        );
        assert_eq!(log.lines().len(), 2, "no warning after the last engine");
    }

    #[test]
    fn auto_with_a_single_engine_reports_its_own_error() {
        let loader = FakeLoader::new(&[]);
        let log = RecordingLog::new();
        assert_eq!(run(SMALL_AUTO, OTHER, &loader, &log), Err(missing(EngineKind::Whisper).to_string()));
        assert!(log.lines().is_empty());
    }

    #[test]
    fn explicit_engine_never_falls_back() {
        let loader = FakeLoader::new(&[EngineKind::Whisper]);
        let log = RecordingLog::new();
        let request = EngineRequest { requested: "tinyasr", whisper_size: "small" };
        assert_eq!(run(request, MACOS_ARM64, &loader, &log), Err(missing(EngineKind::TinyAsr).to_string()));
        assert_eq!(loader.attempts(), [EngineKind::TinyAsr]);
        assert!(log.lines().is_empty());
    }

    #[test]
    fn explicit_qwen3_asr_on_macos_loads_qwen_without_fallback() {
        for platform in [MACOS_ARM64, MACOS_X64] {
            let loader = FakeLoader::new(&[EngineKind::TinyAsr, EngineKind::Whisper]);
            let log = RecordingLog::new();
            let request = EngineRequest { requested: "qwen3_asr", whisper_size: "small" };
            assert_eq!(run(request, platform, &loader, &log), Err(missing(EngineKind::Qwen3Asr).to_string()));
            assert_eq!(loader.attempts(), [EngineKind::Qwen3Asr]);
            assert!(log.lines().is_empty());
        }
    }

    #[test]
    fn explicit_working_engine_is_returned() {
        let loader = FakeLoader::new(&[EngineKind::Whisper]);
        let log = RecordingLog::new();
        let request = EngineRequest { requested: "whisper", whisper_size: "small" };
        assert_eq!(run(request, WINDOWS_X64, &loader, &log), Ok(("Whisper small".into(), EngineKind::Whisper)));
    }

    #[test]
    fn resolution_errors_are_reported_without_loading() {
        let loader = FakeLoader::new(&[EngineKind::Whisper]);
        let log = RecordingLog::new();
        let request = EngineRequest { requested: "qwen3_asr", whisper_size: "small" };
        assert_eq!(
            run(request, OTHER, &loader, &log),
            Err("Qwen3-ASR local está disponible en Windows x64 y macOS.".into())
        );
        assert!(loader.attempts().is_empty());
    }

    #[test]
    fn model_loader_reports_the_first_missing_file_of_each_engine() {
        let dir = tempdir().unwrap();
        let loader = ModelLoader {
            models_dir: dir.path().to_path_buf(),
            language: Some("es".into()),
            parallelism: 4,
            whisper_size: "small".into(),
        };
        let path_of = |kind| match loader.load(kind) {
            Err(TranscriberError::ModelMissing { path, .. }) => path,
            Err(other) => panic!("{kind:?}: unexpected {other}"),
            Ok(_) => panic!("{kind:?} must fail without models"),
        };
        assert_eq!(path_of(EngineKind::Qwen3Asr), dir.path().join("qwen3-asr-0.6b/conv_frontend.onnx"));
        assert_eq!(path_of(EngineKind::TinyAsr), dir.path().join("tinyasr/en-es-it-pt.tzf"));
        assert_eq!(path_of(EngineKind::Whisper), dir.path().join("whisper-small/small-encoder.int8.onnx"));
    }
}

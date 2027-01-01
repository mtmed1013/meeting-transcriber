//! Whisper engine over sherpa-onnx (int8 ONNX export: `<size>-encoder.int8.onnx`,
//! `<size>-decoder.int8.onnx`, `<size>-tokens.txt` under `whisper-<size>/`).
//!
//! Limitation: only the `small` files are pinned by the installers today. Any other configured
//! size resolves the same naming pattern and fails with `ModelMissing` unless those files exist.

use crate::session::WHISPER_NAME_PREFIX;
use crate::sherpa::{SherpaRecognizer, path_string, with_runtime};
use crate::transcriber::{Transcriber, TranscriberError, require_model_files};
use sherpa_onnx::{OfflineRecognizerConfig, OfflineWhisperModelConfig};
use std::path::{Path, PathBuf};

/// Sub-directory prefix: the bundle of size `small` lives in `whisper-small/`.
pub const MODEL_SUBDIR_PREFIX: &str = "whisper-";
/// Whisper task: transcription in the spoken language (never translation).
pub const TASK: &str = "transcribe";

/// Display name for `size`, e.g. `Whisper small`. Pure.
pub fn engine_name(size: &str) -> String {
    format!("{WHISPER_NAME_PREFIX} {size}")
}

/// Whisper language code: the ISO code itself; `None` lets Whisper detect it. Pure.
pub fn whisper_language(code: Option<&str>) -> Option<String> {
    code.map(str::trim).filter(|code| !code.is_empty()).map(str::to_string)
}

/// Bundle directory of `size` under `models_dir`.
pub fn bundle_dir(models_dir: &Path, size: &str) -> PathBuf {
    models_dir.join(format!("{MODEL_SUBDIR_PREFIX}{size}"))
}

/// Model files of `size`: encoder, decoder and tokens, in the order they are checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhisperFiles {
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub tokens: PathBuf,
}

impl WhisperFiles {
    /// Paths of `size` under `models_dir`. Pure.
    pub fn new(models_dir: &Path, size: &str) -> Self {
        let dir = bundle_dir(models_dir, size);
        Self {
            encoder: dir.join(format!("{size}-encoder.int8.onnx")),
            decoder: dir.join(format!("{size}-decoder.int8.onnx")),
            tokens: dir.join(format!("{size}-tokens.txt")),
        }
    }

    fn in_order(&self) -> [&PathBuf; 3] {
        [&self.encoder, &self.decoder, &self.tokens]
    }
}

/// Recognizer configuration for `files`. Pure.
pub fn recognizer_config(files: &WhisperFiles, language: Option<&str>, parallelism: usize) -> OfflineRecognizerConfig {
    let mut config = OfflineRecognizerConfig::default();
    config.model_config.whisper = OfflineWhisperModelConfig {
        encoder: path_string(&files.encoder),
        decoder: path_string(&files.decoder),
        language: whisper_language(language),
        task: Some(TASK.to_string()),
        ..Default::default()
    };
    config.model_config.tokens = path_string(&files.tokens);
    with_runtime(config, parallelism)
}

/// Loaded Whisper recognizer.
pub struct WhisperTranscriber {
    recognizer: SherpaRecognizer,
}

impl WhisperTranscriber {
    /// Loads the `size` bundle from `models_dir`; `language` is an ISO code or `None` to detect it.
    pub fn load(
        models_dir: &Path,
        size: &str,
        language: Option<&str>,
        parallelism: usize,
    ) -> Result<Self, TranscriberError> {
        let name = engine_name(size);
        let files = WhisperFiles::new(models_dir, size);
        require_model_files(files.in_order(), &name)?;
        let recognizer = SherpaRecognizer::create(&name, &recognizer_config(&files, language, parallelism), None)?;
        Ok(Self { recognizer })
    }
}

impl Transcriber for WhisperTranscriber {
    fn name(&self) -> &str {
        self.recognizer.engine()
    }

    fn transcribe(&self, audio: &[f32]) -> Result<String, TranscriberError> {
        self.recognizer.transcribe(audio)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn name_starts_with_the_prefix_used_for_short_block_padding() {
        assert_eq!(engine_name("small"), "Whisper small");
        assert!(engine_name("medium").starts_with(WHISPER_NAME_PREFIX));
    }

    #[test]
    fn language_is_the_iso_code_or_autodetect() {
        assert_eq!(whisper_language(Some("es")), Some("es".into()));
        assert_eq!(whisper_language(Some("en")), Some("en".into()));
        assert_eq!(whisper_language(Some("fr")), Some("fr".into()));
        assert_eq!(whisper_language(None), None);
        assert_eq!(whisper_language(Some(" ")), None);
    }

    #[test]
    fn files_follow_the_size_naming_pattern() {
        let files = WhisperFiles::new(Path::new("/m"), "small");
        assert_eq!(files.encoder, Path::new("/m/whisper-small/small-encoder.int8.onnx"));
        assert_eq!(files.decoder, Path::new("/m/whisper-small/small-decoder.int8.onnx"));
        assert_eq!(files.tokens, Path::new("/m/whisper-small/small-tokens.txt"));
        assert_eq!(WhisperFiles::new(Path::new("/m"), "base").tokens, Path::new("/m/whisper-base/base-tokens.txt"));
    }

    #[test]
    fn recognizer_config_sets_files_language_and_task() {
        let files = WhisperFiles::new(Path::new("/m"), "small");
        let config = recognizer_config(&files, Some("es"), 6);
        let shown = |path: &std::path::Path| path.display().to_string();
        let whisper = &config.model_config.whisper;
        assert_eq!(whisper.encoder.as_deref(), Some(shown(&files.encoder).as_str()));
        assert_eq!(whisper.decoder.as_deref(), Some(shown(&files.decoder).as_str()));
        assert_eq!(whisper.language.as_deref(), Some("es"));
        assert_eq!(whisper.task.as_deref(), Some("transcribe"));
        assert_eq!(config.model_config.tokens.as_deref(), Some(shown(&files.tokens).as_str()));
        assert_eq!(config.model_config.num_threads, 3);
        assert_eq!(config.model_config.provider.as_deref(), Some("cpu"));
        assert_eq!(recognizer_config(&files, None, 6).model_config.whisper.language, None);
    }

    #[test]
    fn missing_files_name_the_first_missing_path() {
        let dir = tempdir().unwrap();
        let error = WhisperTranscriber::load(dir.path(), "small", Some("es"), 4).err().expect("must fail");
        let files = WhisperFiles::new(dir.path(), "small");
        assert_eq!(error, TranscriberError::ModelMissing { engine: "Whisper small".into(), path: files.encoder.clone() });
        assert!(error.to_string().starts_with("No se encontró el modelo local de Whisper small:"));

        std::fs::create_dir_all(files.encoder.parent().unwrap()).unwrap();
        std::fs::write(&files.encoder, b"x").unwrap();
        std::fs::write(&files.decoder, b"x").unwrap();
        let error = WhisperTranscriber::load(dir.path(), "small", None, 4).err().expect("must fail");
        assert_eq!(error, TranscriberError::ModelMissing { engine: "Whisper small".into(), path: files.tokens });
    }

    /// Real inference. Runs only with `MT_WHISPER_DIR` (the `whisper-small` directory); `MT_WAV`
    /// may point to a Spanish 16 kHz clip.
    #[test]
    #[ignore = "requires MT_WHISPER_DIR with the Whisper small int8 files"]
    fn real_model_transcribes() {
        let Ok(bundle) = std::env::var("MT_WHISPER_DIR") else { return };
        let bundle = PathBuf::from(bundle);
        let models_dir = bundle.parent().expect("bundle parent");
        let transcriber = WhisperTranscriber::load(models_dir, "small", Some("es"), 8).expect("load");
        assert_eq!(transcriber.name(), "Whisper small");
        assert_eq!(transcriber.transcribe(&[]), Err(TranscriberError::EmptyAudio));
        if let Ok(wav) = std::env::var("MT_WAV") {
            let samples = crate::wav::read_mono_16k(Path::new(&wav)).expect("read wav");
            let text = transcriber.transcribe(&samples).expect("transcribe");
            assert!(!text.is_empty(), "clip must produce text");
        }
    }
}

//! TinyASR engine (crate `tinyasr`, Apache-2.0 pinned rev) over 16 kHz mono f32 audio.

use crate::transcriber::{TranscriberError, Transcriber, ensure_non_empty};
use std::path::{Path, PathBuf};

/// Engine name reported to the GUI.
pub const ENGINE_NAME: &str = "TinyASR";
/// Sub-directory of the models dir holding TinyASR files.
pub const MODEL_SUBDIR: &str = "tinyasr";
/// Recognizer pack file name (uncompressed `.tzf`).
pub const ASR_FILE_NAME: &str = "en-es-it-pt.tzf";
/// Silero VAD ONNX file name.
pub const VAD_FILE_NAME: &str = "silero_vad.onnx";
/// Upper bound of inference threads.
pub const MAX_THREADS: usize = 4;
/// Thread count used when the host does not report parallelism (Python default `cpu_count or 2`).
pub const FALLBACK_PARALLELISM: usize = 2;
/// Words are joined with this separator.
pub const WORD_SEPARATOR: &str = " ";

/// Thread count: `max(1, min(MAX_THREADS, parallelism / 2))`. Pure.
pub fn thread_count(parallelism: usize) -> usize {
    (parallelism / 2).clamp(1, MAX_THREADS)
}

/// Joins recognized word texts with single spaces, trimming each piece and dropping blanks. Pure.
pub fn join_words<'a>(texts: impl IntoIterator<Item = &'a str>) -> String {
    texts
        .into_iter()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(WORD_SEPARATOR)
}

/// Path of the recognizer pack under `models_dir`.
pub fn asr_path(models_dir: &Path) -> PathBuf {
    models_dir.join(MODEL_SUBDIR).join(ASR_FILE_NAME)
}

/// Path of the VAD model under `models_dir`.
pub fn vad_path(models_dir: &Path) -> PathBuf {
    models_dir.join(MODEL_SUBDIR).join(VAD_FILE_NAME)
}

/// Verifies a model file exists and is non-empty (mirrors Python `_require_model`).
pub fn require_model(path: &Path) -> Result<(), TranscriberError> {
    let usable = std::fs::metadata(path).map(|m| m.is_file() && m.len() > 0).unwrap_or(false);
    if usable {
        Ok(())
    } else {
        Err(TranscriberError::ModelMissing {
            engine: ENGINE_NAME.to_string(),
            path: path.to_path_buf(),
        })
    }
}

/// Loaded TinyASR models plus the single language they recognize.
pub struct TinyAsrTranscriber {
    models: tinyasr::Models,
    language: String,
    beam: usize,
}

impl TinyAsrTranscriber {
    /// Loads both model files from `models_dir`. `language` must be a concrete code (`es`, `en`, ...).
    pub fn load(models_dir: &Path, language: Option<&str>, parallelism: usize) -> Result<Self, TranscriberError> {
        let language = language
            .ok_or_else(|| TranscriberError::LanguageRequired { engine: ENGINE_NAME.to_string() })?
            .to_string();
        let asr = asr_path(models_dir);
        let vad = vad_path(models_dir);
        require_model(&asr)?;
        require_model(&vad)?;
        let load_error = |reason: &str| TranscriberError::Load {
            engine: ENGINE_NAME.to_string(),
            reason: reason.to_string(),
        };
        let asr_bytes = std::fs::read(&asr).map_err(|e| load_error(&e.to_string()))?;
        let vad_bytes = std::fs::read(&vad).map_err(|e| load_error(&e.to_string()))?;
        let mut models = tinyasr::Models::load(tinyasr::Files { asr: &asr_bytes, vad: &vad_bytes })
            .map_err(load_error)?;
        models.set_threads(thread_count(parallelism));
        Ok(Self { models, language, beam: tinyasr::DEFAULT_BEAM })
    }
}

impl Transcriber for TinyAsrTranscriber {
    fn name(&self) -> &str {
        ENGINE_NAME
    }

    fn transcribe(&self, audio: &[f32]) -> Result<String, TranscriberError> {
        ensure_non_empty(audio)?;
        let transcribe_error = |reason: &str| TranscriberError::Transcribe {
            engine: ENGINE_NAME.to_string(),
            reason: reason.to_string(),
        };
        let mut session = tinyasr::Transcription::new(&self.models, &self.language, self.beam)
            .map_err(|reason| transcribe_error(&reason))?;
        // The iterator only yields words once the audio is pushed and marked finished.
        session.push(audio);
        session.finish();
        let words: Vec<String> = session.flatten().map(|word| word.text).collect();
        Ok(join_words(words.iter().map(String::as_str)))
    }
}

/// Available parallelism of the host, with the Python fallback when unknown.
pub fn host_parallelism() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(FALLBACK_PARALLELISM)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn engine_name_is_tinyasr() {
        assert_eq!(ENGINE_NAME, "TinyASR");
    }

    #[test]
    fn thread_count_is_half_parallelism_clamped() {
        assert_eq!(thread_count(0), 1);
        assert_eq!(thread_count(1), 1);
        assert_eq!(thread_count(2), 1);
        assert_eq!(thread_count(6), 3);
        assert_eq!(thread_count(16), MAX_THREADS);
    }

    #[test]
    fn join_words_trims_and_skips_blanks() {
        assert_eq!(join_words(["hola", " ", " mundo ", ""]), "hola mundo");
        assert_eq!(join_words(std::iter::empty::<&str>()), "");
    }

    #[test]
    fn model_paths_live_under_tinyasr_subdir() {
        let dir = Path::new("/m");
        assert_eq!(asr_path(dir), Path::new("/m/tinyasr/en-es-it-pt.tzf"));
        assert_eq!(vad_path(dir), Path::new("/m/tinyasr/silero_vad.onnx"));
    }

    #[test]
    fn missing_model_error_names_the_path() {
        let dir = tempdir().unwrap();
        let error = TinyAsrTranscriber::load(dir.path(), Some("es"), 4)
            .err()
            .expect("missing model must fail");
        let expected = asr_path(dir.path());
        assert_eq!(
            error,
            TranscriberError::ModelMissing { engine: "TinyASR".into(), path: expected.clone() }
        );
        assert!(error.to_string().contains(&expected.display().to_string()));
        assert!(error.to_string().starts_with("No se encontró el modelo local de TinyASR:"));
    }

    #[test]
    fn empty_model_file_counts_as_missing() {
        let dir = tempdir().unwrap();
        let path = asr_path(dir.path());
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"").unwrap();
        assert!(matches!(require_model(&path), Err(TranscriberError::ModelMissing { .. })));
    }

    #[test]
    fn auto_language_is_rejected_before_touching_models() {
        let dir = tempdir().unwrap();
        let error = TinyAsrTranscriber::load(dir.path(), None, 4).err().expect("auto must fail");
        assert_eq!(error, TranscriberError::LanguageRequired { engine: "TinyASR".into() });
    }

    /// Real inference on a Spanish clip. Runs only when both `MT_TINYASR_MODEL` and
    /// `MT_TINYASR_VAD` are set; `MT_TINYASR_WAV` may point to an Spanish 16 kHz clip (defaults to
    /// silence, which must yield empty text without error).
    #[test]
    #[ignore = "requires MT_TINYASR_MODEL and MT_TINYASR_VAD model files"]
    fn real_model_transcribes_without_error() {
        let (Ok(model), Ok(vad)) = (std::env::var("MT_TINYASR_MODEL"), std::env::var("MT_TINYASR_VAD")) else {
            return;
        };
        let asr_bytes = std::fs::read(model).expect("read model");
        let vad_bytes = std::fs::read(vad).expect("read vad");
        let models = tinyasr::Models::load(tinyasr::Files { asr: &asr_bytes, vad: &vad_bytes }).expect("load");
        let transcriber = TinyAsrTranscriber { models, language: "es".into(), beam: tinyasr::DEFAULT_BEAM };
        let silence = vec![0.0_f32; 16_000];
        assert_eq!(transcriber.transcribe(&silence).expect("silence"), "");
        if let Ok(wav_path) = std::env::var("MT_TINYASR_WAV") {
            let samples = crate::wav::read_mono_16k(Path::new(&wav_path)).expect("read wav");
            let text = transcriber.transcribe(&samples).expect("transcribe clip");
            assert!(!text.trim().is_empty(), "clip must produce words");
        }
    }
}

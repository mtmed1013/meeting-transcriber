//! Qwen3-ASR 0.6B int8 engine over sherpa-onnx (same 6-file bundle as the Python worker).

use crate::sherpa::{SherpaRecognizer, path_string, with_runtime};
use crate::transcriber::{Transcriber, TranscriberError, require_model_files};
use sherpa_onnx::{OfflineQwen3ASRModelConfig, OfflineRecognizerConfig};
use std::path::{Path, PathBuf};

/// Engine name reported to the GUI.
pub const ENGINE_NAME: &str = "Qwen3-ASR 0.6B";
/// Sub-directory of the models dir holding the bundle.
pub const MODEL_SUBDIR: &str = "qwen3-asr-0.6b";
pub const CONV_FRONTEND_FILE: &str = "conv_frontend.onnx";
pub const ENCODER_FILE: &str = "encoder.int8.onnx";
pub const DECODER_FILE: &str = "decoder.int8.onnx";
pub const TOKENIZER_DIR: &str = "tokenizer";
/// Files inside [`TOKENIZER_DIR`], in the Python check order.
pub const TOKENIZER_FILES: [&str; 3] = ["vocab.json", "tokenizer_config.json", "merges.txt"];
/// Qwen3-ASR consumes 128-bin features.
pub const FEATURE_DIM: i32 = 128;
pub const MAX_TOTAL_LEN: i32 = 1024;
pub const MAX_NEW_TOKENS: i32 = 256;
/// Stream option that fixes the language.
pub const LANGUAGE_OPTION: &str = "language";

/// Qwen3-ASR language name for an ISO code; `None` lets the model detect it. Pure.
pub fn qwen_language(code: Option<&str>) -> Option<&'static str> {
    match code? {
        "es" => Some("Spanish"),
        "en" => Some("English"),
        _ => None,
    }
}

/// Bundle directory under `models_dir`.
pub fn bundle_dir(models_dir: &Path) -> PathBuf {
    models_dir.join(MODEL_SUBDIR)
}

/// Every bundle file, in the order they are checked.
pub fn required_files(models_dir: &Path) -> Vec<PathBuf> {
    let dir = bundle_dir(models_dir);
    let tokenizer = dir.join(TOKENIZER_DIR);
    [CONV_FRONTEND_FILE, ENCODER_FILE, DECODER_FILE]
        .iter()
        .map(|file| dir.join(file))
        .chain(TOKENIZER_FILES.iter().map(|file| tokenizer.join(file)))
        .collect()
}

/// Recognizer configuration for the bundle under `models_dir`. Pure.
pub fn recognizer_config(models_dir: &Path, parallelism: usize) -> OfflineRecognizerConfig {
    let dir = bundle_dir(models_dir);
    let mut config = OfflineRecognizerConfig::default();
    config.feat_config.feature_dim = FEATURE_DIM;
    config.model_config.qwen3_asr = OfflineQwen3ASRModelConfig {
        conv_frontend: path_string(&dir.join(CONV_FRONTEND_FILE)),
        encoder: path_string(&dir.join(ENCODER_FILE)),
        decoder: path_string(&dir.join(DECODER_FILE)),
        tokenizer: path_string(&dir.join(TOKENIZER_DIR)),
        max_total_len: MAX_TOTAL_LEN,
        max_new_tokens: MAX_NEW_TOKENS,
        ..Default::default()
    };
    // Qwen3-ASR reads its tokenizer directory; sherpa-onnx still expects the field set.
    config.model_config.tokens = Some(String::new());
    with_runtime(config, parallelism)
}

/// Loaded Qwen3-ASR recognizer.
pub struct Qwen3AsrTranscriber {
    recognizer: SherpaRecognizer,
}

impl Qwen3AsrTranscriber {
    /// Loads the bundle from `models_dir`; `language` is an ISO code or `None` for autodetection.
    pub fn load(models_dir: &Path, language: Option<&str>, parallelism: usize) -> Result<Self, TranscriberError> {
        require_model_files(&required_files(models_dir), ENGINE_NAME)?;
        let option = qwen_language(language).map(|name| (LANGUAGE_OPTION, name.to_string()));
        let recognizer = SherpaRecognizer::create(ENGINE_NAME, &recognizer_config(models_dir, parallelism), option)?;
        Ok(Self { recognizer })
    }
}

impl Transcriber for Qwen3AsrTranscriber {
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
    fn language_maps_es_and_en_and_detects_the_rest() {
        assert_eq!(qwen_language(Some("es")), Some("Spanish"));
        assert_eq!(qwen_language(Some("en")), Some("English"));
        assert_eq!(qwen_language(None), None);
        assert_eq!(qwen_language(Some("fr")), None);
    }

    #[test]
    fn bundle_paths_match_the_python_layout() {
        let files = required_files(Path::new("/m"));
        let expected: Vec<PathBuf> = [
            "conv_frontend.onnx",
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "tokenizer/vocab.json",
            "tokenizer/tokenizer_config.json",
            "tokenizer/merges.txt",
        ]
        .iter()
        .map(|file| Path::new("/m/qwen3-asr-0.6b").join(file))
        .collect();
        assert_eq!(files, expected);
    }

    #[test]
    fn recognizer_config_points_at_the_bundle_with_python_limits() {
        let config = recognizer_config(Path::new("/m"), 16);
        let bundle = Path::new("/m").join("qwen3-asr-0.6b");
        let shown = |path: std::path::PathBuf| Some(path.display().to_string());
        let qwen = &config.model_config.qwen3_asr;
        assert_eq!(qwen.conv_frontend.clone().map(std::path::PathBuf::from).map(|p| p.display().to_string()), shown(bundle.join("conv_frontend.onnx")));
        assert_eq!(qwen.encoder.clone().map(std::path::PathBuf::from).map(|p| p.display().to_string()), shown(bundle.join("encoder.int8.onnx")));
        assert_eq!(qwen.decoder.clone().map(std::path::PathBuf::from).map(|p| p.display().to_string()), shown(bundle.join("decoder.int8.onnx")));
        assert_eq!(qwen.tokenizer.clone().map(std::path::PathBuf::from).map(|p| p.display().to_string()), shown(bundle.join("tokenizer")));
        assert_eq!((qwen.max_total_len, qwen.max_new_tokens), (1024, 256));
        assert_eq!(config.feat_config.feature_dim, 128);
        assert_eq!(config.model_config.num_threads, 4);
        assert_eq!(config.model_config.provider.as_deref(), Some("cpu"));
    }

    #[test]
    fn missing_bundle_names_the_first_missing_file() {
        let dir = tempdir().unwrap();
        let error = Qwen3AsrTranscriber::load(dir.path(), Some("es"), 4).err().expect("must fail");
        let expected = dir.path().join("qwen3-asr-0.6b").join("conv_frontend.onnx");
        assert_eq!(error, TranscriberError::ModelMissing { engine: ENGINE_NAME.into(), path: expected.clone() });
        assert!(error.to_string().starts_with("No se encontró el modelo local de Qwen3-ASR 0.6B:"));
        assert!(error.to_string().contains(&expected.display().to_string()));
    }

    #[test]
    fn a_missing_tokenizer_file_is_reported_after_the_onnx_files() {
        let dir = tempdir().unwrap();
        let files = required_files(dir.path());
        std::fs::create_dir_all(files[5].parent().unwrap()).unwrap();
        for file in &files[..3] {
            std::fs::write(file, b"x").unwrap();
        }
        let error = Qwen3AsrTranscriber::load(dir.path(), None, 4).err().expect("must fail");
        assert_eq!(error, TranscriberError::ModelMissing { engine: ENGINE_NAME.into(), path: files[3].clone() });
    }

    /// Real inference. Runs only with `MT_QWEN_DIR` (the bundle directory); `MT_WAV` may point to
    /// a Spanish 16 kHz clip.
    #[test]
    #[ignore = "requires MT_QWEN_DIR with the Qwen3-ASR bundle"]
    fn real_model_transcribes() {
        let Ok(bundle) = std::env::var("MT_QWEN_DIR") else { return };
        let bundle = PathBuf::from(bundle);
        let models_dir = bundle.parent().expect("bundle parent");
        assert_eq!(bundle.file_name().and_then(|n| n.to_str()), Some(MODEL_SUBDIR), "MT_QWEN_DIR must end in {MODEL_SUBDIR}");
        let transcriber = Qwen3AsrTranscriber::load(models_dir, Some("es"), 8).expect("load");
        assert_eq!(transcriber.name(), ENGINE_NAME);
        assert_eq!(transcriber.transcribe(&[]), Err(TranscriberError::EmptyAudio));
        if let Ok(wav) = std::env::var("MT_WAV") {
            let samples = crate::wav::read_mono_16k(Path::new(&wav)).expect("read wav");
            let text = transcriber.transcribe(&samples).expect("transcribe");
            assert!(!text.is_empty(), "clip must produce text");
        }
    }
}

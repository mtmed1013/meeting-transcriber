//! Shared sherpa-onnx offline recognizer plumbing for Qwen3-ASR and Whisper: one recognizer kept
//! loaded, one stream per block.

use crate::SAMPLE_RATE;
use crate::transcriber::{TranscriberError, ensure_non_empty, thread_count};
use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig};
use std::path::Path;

/// Execution provider: CPU only, like the Python worker.
pub const PROVIDER: &str = "cpu";
/// Reason shown when sherpa-onnx refuses the configuration (it returns no details).
pub const CREATE_FAILED: &str = "sherpa-onnx rechazó la configuración del modelo";
/// Reason shown when a decoded stream returns no result.
pub const NO_RESULT: &str = "sherpa-onnx no devolvió resultado";

/// Path as the UTF-8 string sherpa-onnx expects.
pub fn path_string(path: &Path) -> Option<String> {
    Some(path.to_string_lossy().into_owned())
}

/// Applies the settings shared by every engine: CPU provider and [`thread_count`] threads.
pub fn with_runtime(mut config: OfflineRecognizerConfig, parallelism: usize) -> OfflineRecognizerConfig {
    config.model_config.provider = Some(PROVIDER.to_string());
    config.model_config.num_threads = i32::try_from(thread_count(parallelism)).unwrap_or(1);
    config
}

/// A loaded offline recognizer plus the per-stream option that selects the language.
pub struct SherpaRecognizer {
    engine: String,
    recognizer: OfflineRecognizer,
    /// `(key, value)` set on every stream, e.g. Qwen3-ASR's `("language", "Spanish")`.
    stream_option: Option<(&'static str, String)>,
}

impl SherpaRecognizer {
    /// Creates the recognizer for `engine` from `config`.
    pub fn create(
        engine: &str,
        config: &OfflineRecognizerConfig,
        stream_option: Option<(&'static str, String)>,
    ) -> Result<Self, TranscriberError> {
        let recognizer = OfflineRecognizer::create(config).ok_or_else(|| TranscriberError::Load {
            engine: engine.to_string(),
            reason: CREATE_FAILED.to_string(),
        })?;
        Ok(Self { engine: engine.to_string(), recognizer, stream_option })
    }

    /// Engine display name.
    pub fn engine(&self) -> &str {
        &self.engine
    }

    /// Decodes one non-empty block in a fresh stream; returns the trimmed text.
    pub fn transcribe(&self, audio: &[f32]) -> Result<String, TranscriberError> {
        ensure_non_empty(audio)?;
        let stream = self.recognizer.create_stream();
        if let Some((key, value)) = &self.stream_option {
            stream.set_option(key, value);
        }
        stream.accept_waveform(SAMPLE_RATE as i32, audio);
        self.recognizer.decode(&stream);
        stream
            .get_result()
            .map(|result| result.text.trim().to_string())
            .ok_or_else(|| TranscriberError::Transcribe { engine: self.engine.clone(), reason: NO_RESULT.to_string() })
    }
}

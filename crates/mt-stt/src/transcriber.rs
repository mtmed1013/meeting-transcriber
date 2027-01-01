//! Transcriber seam shared by every STT engine, plus its error type.

use std::path::{Path, PathBuf};
use thiserror::Error;

/// Errors raised by engines. Messages are user-facing Spanish, mirroring the Python worker.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum TranscriberError {
    /// A required local model file is missing or empty.
    #[error("No se encontró el modelo local de {engine}: {path}. Vuelve a ejecutar el instalador de esta plataforma.")]
    ModelMissing { engine: String, path: PathBuf },
    /// The engine received an empty audio block.
    #[error("El motor recibió un bloque de audio vacío.")]
    EmptyAudio,
    /// The engine could not be created with the given configuration.
    #[error("No se pudo cargar {engine}: {reason}")]
    Load { engine: String, reason: String },
    /// Inference failed.
    #[error("Falló la transcripción con {engine}: {reason}")]
    Transcribe { engine: String, reason: String },
    /// The configured language is not usable by this engine.
    #[error("{engine} requiere un idioma fijo; configura TRANSCRIPTION_LANGUAGE (por ejemplo es o en).")]
    LanguageRequired { engine: String },
}

/// Speech-to-text engine over mono 16 kHz f32 audio.
pub trait Transcriber {
    /// Human-readable engine name, e.g. `TinyASR`. Whisper engines start with `Whisper`.
    fn name(&self) -> &str;
    /// Transcribes one non-empty block; returns the recognized text (may be blank).
    fn transcribe(&self, audio: &[f32]) -> Result<String, TranscriberError>;
}

/// Returns `Err(EmptyAudio)` for an empty block, otherwise `Ok(())`.
pub fn ensure_non_empty(audio: &[f32]) -> Result<(), TranscriberError> {
    if audio.is_empty() { Err(TranscriberError::EmptyAudio) } else { Ok(()) }
}

/// Upper bound of inference threads.
pub const MAX_THREADS: usize = 4;
/// Thread count used when the host does not report parallelism (Python default `cpu_count or 2`).
pub const FALLBACK_PARALLELISM: usize = 2;

/// Thread count shared by every engine: `max(1, min(MAX_THREADS, parallelism / 2))`. Pure.
pub fn thread_count(parallelism: usize) -> usize {
    (parallelism / 2).clamp(1, MAX_THREADS)
}

/// Available parallelism of the host, with the Python fallback when unknown.
pub fn host_parallelism() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(FALLBACK_PARALLELISM)
}

/// Verifies a model file of `engine` exists and is non-empty (mirrors Python `_require_model`).
pub fn require_model_file(path: &Path, engine: &str) -> Result<(), TranscriberError> {
    let usable = std::fs::metadata(path).map(|m| m.is_file() && m.len() > 0).unwrap_or(false);
    if usable {
        Ok(())
    } else {
        Err(TranscriberError::ModelMissing { engine: engine.to_string(), path: path.to_path_buf() })
    }
}

/// Checks `paths` in order and reports the first missing one.
pub fn require_model_files<'a>(paths: impl IntoIterator<Item = &'a PathBuf>, engine: &str) -> Result<(), TranscriberError> {
    paths.into_iter().try_for_each(|path| require_model_file(path, engine))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn thread_count_is_half_parallelism_clamped() {
        assert_eq!(thread_count(0), 1);
        assert_eq!(thread_count(2), 1);
        assert_eq!(thread_count(6), 3);
        assert_eq!(thread_count(16), MAX_THREADS);
    }

    #[test]
    fn the_first_missing_file_is_reported() {
        let dir = tempdir().unwrap();
        let present = dir.path().join("a.onnx");
        std::fs::write(&present, b"x").unwrap();
        let empty = dir.path().join("b.onnx");
        std::fs::write(&empty, b"").unwrap();
        let absent = dir.path().join("c.onnx");
        assert_eq!(require_model_files([&present], "E"), Ok(()));
        assert_eq!(
            require_model_files([&present, &empty, &absent], "E"),
            Err(TranscriberError::ModelMissing { engine: "E".into(), path: empty })
        );
    }
}

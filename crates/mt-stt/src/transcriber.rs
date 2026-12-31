//! Transcriber seam shared by every STT engine, plus its error type.

use std::path::PathBuf;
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

//! Rust-native STT worker core: GUI JSON-lines protocol, env configuration,
//! note writing, block/flush logic, macOS and Windows live capture and the TinyASR engine over
//! 16 kHz audio.

pub mod capture;
pub mod cli;
pub mod clock;
pub mod config;
pub mod env;
pub mod note;
pub mod protocol;
pub mod session;
pub mod sigint;
pub mod smoke;
pub mod speaker;
pub mod stdin_stop;
pub mod stop;
pub mod tinyasr;
pub mod transcriber;
pub mod wav;

/// Sample rate of all audio handled by the worker (mono f32 in [-1, 1]).
pub const SAMPLE_RATE: usize = 16_000;
/// Seconds of audio per transcription block.
pub const BLOCK_SECONDS: usize = 30;

//! Windows capture: independent shared-mode WASAPI readers and a bounded-latency mixer, ported from
//! `windows_audio.py`.
//!
//! Everything here is platform-neutral and runs against injected backends and clocks, except the
//! `wasapi_backend` adapter, which only exists on Windows.

pub mod blocks;
pub mod check;
pub mod devices;
pub mod listing;
pub mod mixer;
pub mod queue;
pub mod reader;
pub mod session;
#[cfg(test)]
mod sim;
pub mod supervisor;
pub mod threads;
#[cfg(windows)]
pub mod wasapi_backend;

use devices::AudioBackend;

/// Error on platforms without WASAPI.
pub const ERROR_UNSUPPORTED: &str = "WASAPI solo está disponible en Windows";

/// Connects the calling thread to the Windows audio system.
#[cfg(windows)]
pub fn connect() -> Result<Box<dyn AudioBackend>, String> {
    Ok(Box::new(wasapi_backend::WasapiBackend::connect()?))
}

/// Connects the calling thread to the Windows audio system.
#[cfg(not(windows))]
pub fn connect() -> Result<Box<dyn AudioBackend>, String> {
    Err(ERROR_UNSUPPORTED.to_string())
}

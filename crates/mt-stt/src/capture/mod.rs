//! Audio capture pipeline: macOS helper framing/mixing (F2) and, later, Windows WASAPI (F3).
//!
//! The pure pieces (`frame`, `buffer`, `mixer`, `levels`, `live`) are platform-neutral so they
//! can be unit-tested everywhere; only `helper`/`macos` spawn the native macOS helper.

pub mod buffer;
pub mod frame;
pub mod helper;
pub mod interrupt;
pub mod levels;
pub mod live;
pub mod macos;
pub mod mixer;

pub use frame::{CapturePacket, Source};

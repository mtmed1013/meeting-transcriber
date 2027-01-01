//! WAV loading for the `--wav` smoke mode: mono, 16 kHz, f32 in [-1, 1].

use crate::SAMPLE_RATE;
use std::path::Path;
use thiserror::Error;

/// Full-scale magnitude used to normalize signed integer PCM.
const PCM_I16_SCALE: f32 = 32_768.0;

/// Errors while reading a smoke-test WAV file.
#[derive(Debug, Error)]
pub enum WavError {
    /// The file could not be decoded.
    #[error("No se pudo leer el WAV {path}: {reason}")]
    Read { path: String, reason: String },
    /// The file sample rate is not the worker rate.
    #[error("El WAV {path} debe estar a {expected} Hz; tiene {found} Hz.")]
    SampleRate { path: String, expected: u32, found: u32 },
}

/// Averages interleaved frames of `channels` into mono samples. Pure.
pub fn mono_from_interleaved(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    interleaved
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
        .collect()
}

/// Reads a WAV file as mono 16 kHz f32 samples.
pub fn read_mono_16k(path: &Path) -> Result<Vec<f32>, WavError> {
    let display = path.display().to_string();
    let read_error = |reason: String| WavError::Read { path: display.clone(), reason };
    let mut reader = hound::WavReader::open(path).map_err(|e| read_error(e.to_string()))?;
    let spec = reader.spec();
    if spec.sample_rate as usize != SAMPLE_RATE {
        return Err(WavError::SampleRate {
            path: display,
            expected: SAMPLE_RATE as u32,
            found: spec.sample_rate,
        });
    }
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<Result<_, _>>()
            .map_err(|e| read_error(e.to_string()))?,
        hound::SampleFormat::Int => reader
            .samples::<i32>()
            .map(|sample| sample.map(|v| v as f32 / pcm_scale(spec.bits_per_sample)))
            .collect::<Result<_, _>>()
            .map_err(|e| read_error(e.to_string()))?,
    };
    Ok(mono_from_interleaved(&interleaved, spec.channels as usize))
}

/// Normalization divisor for integer PCM of `bits` bits.
fn pcm_scale(bits: u16) -> f32 {
    if bits <= 16 {
        PCM_I16_SCALE
    } else {
        (1_u64 << (bits - 1)) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mono_passthrough_for_single_channel() {
        assert_eq!(mono_from_interleaved(&[0.1, -0.2], 1), vec![0.1, -0.2]);
    }

    #[test]
    fn stereo_frames_are_averaged() {
        assert_eq!(mono_from_interleaved(&[1.0, 0.0, -1.0, 1.0], 2), vec![0.5, 0.0]);
    }

    #[test]
    fn pcm_scale_covers_16_and_24_bits() {
        assert_eq!(pcm_scale(16), 32_768.0);
        assert_eq!(pcm_scale(24), 8_388_608.0);
    }
}

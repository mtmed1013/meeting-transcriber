//! Running RMS/peak statistics used by the macOS diagnostics (`_accumulate_audio_level`).

use crate::SAMPLE_RATE;

/// Accumulated level statistics of one stream.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AudioLevelStats {
    pub sum_squares: f64,
    pub sample_count: usize,
    pub peak: f32,
}

impl AudioLevelStats {
    /// Adds one block of samples, treating non-finite values as zero like the Python helper.
    pub fn accumulate(&mut self, samples: &[f32]) {
        for &raw in samples {
            let value = if raw.is_finite() { raw } else { 0.0 } as f64;
            self.sum_squares += value * value;
            self.sample_count += 1;
            self.peak = self.peak.max(value.abs() as f32);
        }
    }

    /// RMS level, `0.0` when nothing was accumulated.
    pub fn rms(&self) -> f64 {
        if self.sample_count == 0 {
            0.0
        } else {
            (self.sum_squares / self.sample_count as f64).sqrt()
        }
    }
}

/// Diagnostics line for one stream, mirroring the Python `report_audio_levels` format.
pub fn level_line(label: &str, stats: &AudioLevelStats, coverage_percent: Option<f64>) -> String {
    let coverage = coverage_percent
        .map(|percent| format!("; cobertura temporal={percent:.1}%"))
        .unwrap_or_default();
    format!(
        "📊 Nivel macOS ({label}): RMS={:.6}; pico={:.6}; muestras={:.1}s{}",
        stats.rms(),
        stats.peak,
        stats.sample_count as f64 / SAMPLE_RATE as f64,
        coverage
    )
}

/// Low-level warning matching the Python thresholds (`0.001` system, `0.005` microphone).
pub fn low_level_warning(source_label: &str, rms: f64) -> Option<String> {
    match source_label {
        "sistema" if rms < 0.001 => Some(
            "⚠️ El audio del sistema está casi silencioso; si hay voces en la reunión, revisa la salida/captura de audio de macOS."
                .to_string(),
        ),
        "micrófono" if rms < 0.005 => Some(
            "⚠️ El nivel del micrófono está bajo; si estabas hablando, revisa el micrófono seleccionado y su nivel de entrada."
                .to_string(),
        ),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulate_reports_rms_peak_and_ignores_non_finite_values() {
        let mut stats = AudioLevelStats::default();
        stats.accumulate(&[0.25, -0.5, f32::NAN, f32::INFINITY]);
        assert_eq!(stats.sample_count, 4);
        assert!((stats.sum_squares - 0.3125).abs() < 1e-9);
        assert_eq!(stats.peak, 0.5);
        assert!((stats.rms() - (0.3125_f64 / 4.0).sqrt()).abs() < 1e-9);
    }

    #[test]
    fn level_line_formats_like_the_python_report() {
        let mut stats = AudioLevelStats::default();
        stats.accumulate(&[0.5; 16_000]);
        let line = level_line("mezcla enviada al transcriptor", &stats, None);
        assert_eq!(
            line,
            "📊 Nivel macOS (mezcla enviada al transcriptor): RMS=0.500000; pico=0.500000; muestras=1.0s"
        );
        let with_coverage = level_line("audio del sistema", &stats, Some(100.0));
        assert!(with_coverage.ends_with("; cobertura temporal=100.0%"));
    }

    #[test]
    fn low_level_warnings_follow_the_thresholds() {
        assert!(low_level_warning("sistema", 0.0005).is_some());
        assert!(low_level_warning("sistema", 0.001).is_none());
        assert!(low_level_warning("micrófono", 0.004).is_some());
        assert!(low_level_warning("micrófono", 0.005).is_none());
        assert!(low_level_warning("mezcla", 0.0).is_none());
    }
}

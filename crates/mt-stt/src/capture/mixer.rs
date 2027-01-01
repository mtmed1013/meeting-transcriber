//! Timestamped system + microphone mixer ported from `macos_audio_capture` in
//! `meeting_transcriber.py` (20 ms windows, 0.35 s jitter, gains, peak normalisation, tail flush).

use crate::capture::buffer::{TimestampedAudioBuffer, samples_to_ns};
use crate::capture::frame::{CapturePacket, Source};
use crate::SAMPLE_RATE;

/// Mixed window length in frames (20 ms at 16 kHz).
pub const MIX_FRAMES: usize = 320;
/// Jitter before a 20 ms window is considered ready, in nanoseconds.
pub const JITTER_NS: i64 = 350_000_000;
/// Diagnostic report interval, in seconds.
pub const DIAGNOSTIC_SECONDS: i64 = 15;
/// Shutdown progress interval, in seconds.
pub const SHUTDOWN_PROGRESS_SECONDS: i64 = 3;
/// Seconds without capture before the shutdown forces the helper close.
pub const GRACEFUL_STOP_SECONDS: i64 = 10;
/// Windows/native packet lifetime numbers are shared by tests and the coordinator.
pub const PROCESS_STOP_TIMEOUT_SECS: u64 = 5;
/// Forced drain bound, in seconds.
pub const FORCE_DRAIN_SECONDS: i64 = 2;
/// Log line when the helper ignores the graceful termination.
pub const LOG_FORCE_IMMEDIATE: &str = "⏩ Se fuerza el cierre inmediato del capturador macOS";
/// Log line when the helper did not answer within the stop timeout.
pub const LOG_FORCE_ON_TIMEOUT: &str = "⚠️ El capturador macOS no respondió; se fuerza su cierre";
/// Log line when the capture did not close in time during shutdown.
pub const LOG_FORCE_ON_SHUTDOWN_GRACE: &str =
    "⚠️ La captura macOS no cerró en 10s; se fuerza el cierre del capturador y se transcribe el audio que ya llegó.";

/// Gains applied to each source before mixing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixGains {
    pub system: f64,
    pub microphone: f64,
}

impl Default for MixGains {
    fn default() -> Self {
        Self { system: 1.0, microphone: 1.0 }
    }
}

/// Frames that had to be zero-filled because one source did not cover them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MixCoverage {
    pub missing_system_frames: usize,
    pub missing_microphone_frames: usize,
}

impl MixCoverage {
    /// Warning line when any span was missing, mirroring the Python message.
    pub fn gap_warning(&self) -> Option<String> {
        if self.missing_system_frames == 0 && self.missing_microphone_frames == 0 {
            return None;
        }
        Some(format!(
            "⚠️ Audio macOS: se rellenaron huecos de captura (sistema={:.2}s, micrófono={:.2}s)",
            self.missing_system_frames as f64 / SAMPLE_RATE as f64,
            self.missing_microphone_frames as f64 / SAMPLE_RATE as f64
        ))
    }
}

/// One 20 ms window duration in nanoseconds.
pub const fn window_ns() -> i64 {
    MIX_FRAMES as i64 * 62_500
}

/// Mixes one window: gains, non-finite sanitisation, then peak normalisation above 1. Pure.
pub fn mix_window(system: &[f32], microphone: &[f32], gains: &MixGains) -> Vec<f32> {
    let system_gain = gains.system as f32;
    let microphone_gain = gains.microphone as f32;
    let mut mixed: Vec<f32> = system
        .iter()
        .zip(microphone)
        .map(|(&s, &m)| sanitize(s * system_gain + m * microphone_gain))
        .collect();
    let peak = mixed.iter().fold(0.0_f32, |acc, value| acc.max(value.abs()));
    if peak > 1.0 {
        for value in &mut mixed {
            *value /= peak;
        }
    }
    mixed
}

/// `np.nan_to_num(..., nan=0.0, posinf=1.0, neginf=-1.0)`.
fn sanitize(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else if value == f32::INFINITY {
        1.0
    } else if value == f32::NEG_INFINITY {
        -1.0
    } else {
        value
    }
}

/// Both source buffers plus their coverage counters, shared by the macOS and Windows mixers.
#[derive(Debug, Default)]
pub struct SourcePair {
    system: TimestampedAudioBuffer,
    microphone: TimestampedAudioBuffer,
    coverage: MixCoverage,
}

impl SourcePair {
    /// Buffers one packet in the timeline of its source.
    pub fn push(&mut self, packet: &CapturePacket) {
        match packet.source {
            Source::System => self.system.append(packet.start_ns, &packet.samples),
            Source::Microphone => self.microphone.append(packet.start_ns, &packet.samples),
        }
    }

    /// Start of the earliest buffered audio of either source.
    pub fn first_start_ns(&self) -> Option<i64> {
        [self.system.first_start_ns(), self.microphone.first_start_ns()].into_iter().flatten().min()
    }

    /// End of the latest buffered audio of either source.
    pub fn end_ns(&self) -> Option<i64> {
        self.system.end_ns().max(self.microphone.end_ns())
    }

    /// Reads `(system, microphone)` aligned at `start_ns`, zero-filling and counting the spans a
    /// source did not cover. `None` when neither source has audio in the window.
    pub fn read_window(&mut self, start_ns: i64, frames: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        let (system, system_covered) = self.system.read_window(start_ns, frames);
        let (microphone, microphone_covered) = self.microphone.read_window(start_ns, frames);
        self.coverage.missing_system_frames += frames - system_covered;
        self.coverage.missing_microphone_frames += frames - microphone_covered;
        (system_covered > 0 || microphone_covered > 0).then_some((system, microphone))
    }

    /// Coverage accumulated so far.
    pub fn coverage(&self) -> MixCoverage {
        self.coverage
    }

    /// Returns the accumulated coverage and starts counting again from zero.
    pub fn take_coverage(&mut self) -> MixCoverage {
        std::mem::take(&mut self.coverage)
    }
}

/// Mixer state: both source buffers, the next window start and the gains.
#[derive(Debug)]
pub struct Mixer {
    sources: SourcePair,
    next_ns: Option<i64>,
    gains: MixGains,
}

impl Mixer {
    /// Creates an empty mixer with the given gains.
    pub fn new(gains: MixGains) -> Self {
        Self {
            sources: SourcePair::default(),
            next_ns: None,
            gains,
        }
    }

    /// Coverage accumulated so far.
    pub fn coverage(&self) -> MixCoverage {
        self.sources.coverage()
    }

    /// Buffers one source packet; the first packet starts the mixing cursor at the earliest source.
    pub fn push(&mut self, packet: &CapturePacket) {
        self.sources.push(packet);
        if self.next_ns.is_none() {
            self.next_ns = self.sources.first_start_ns();
        }
    }

    /// Produces every window that can be mixed now. With `flush_all` it mixes up to the latest
    /// buffered audio; `flush_tail` also emits the final shorter window. Pure given `now_ns`.
    pub fn mix_available(&mut self, now_ns: i64, flush_all: bool, flush_tail: bool) -> Vec<Vec<f32>> {
        let mut windows = Vec::new();
        while let Some(next_ns) = self.next_ns {
            let mut frames = MIX_FRAMES;
            let mut window_end_ns = next_ns + samples_to_ns(frames);
            if flush_all {
                let buffer_end_ns = self.sources.end_ns().unwrap_or(next_ns);
                if window_end_ns > buffer_end_ns {
                    if !flush_tail {
                        break;
                    }
                    let span = buffer_end_ns - next_ns;
                    let rounded = (span as f64 / (1_000_000_000.0 / SAMPLE_RATE as f64)).round() as i64;
                    frames = frames.min(rounded.max(0) as usize);
                    if frames == 0 {
                        break;
                    }
                    window_end_ns = next_ns + samples_to_ns(frames);
                }
            } else if window_end_ns > now_ns - JITTER_NS {
                break;
            }

            if let Some((system, microphone)) = self.sources.read_window(next_ns, frames) {
                windows.push(mix_window(&system, &microphone, &self.gains));
            }
            self.next_ns = Some(window_end_ns);
        }
        windows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port of `np.linspace(0.05, 0.45, frames, dtype=np.float32)`.
    fn ramp(frames: usize) -> Vec<f32> {
        (0..frames)
            .map(|index| {
                if frames <= 1 {
                    0.05_f64
                } else {
                    0.05 + 0.40 * index as f64 / (frames - 1) as f64
                }
            })
            .map(|value| value as f32)
            .collect()
    }

    fn drain(mixer: &mut Mixer, now_ns: i64) -> Vec<f32> {
        mixer
            .mix_available(now_ns, true, true)
            .into_iter()
            .flatten()
            .collect()
    }

    fn single_source_stream(frames: usize) -> Vec<f32> {
        let samples = ramp(frames);
        let start_ns = 1_000_000_000_i64 - samples_to_ns(frames);
        let mut mixer = Mixer::new(MixGains::default());
        mixer.push(&CapturePacket { source: Source::System, start_ns, samples: samples.clone() });
        let mixed = drain(&mut mixer, start_ns + samples_to_ns(frames));
        assert_eq!(mixed, samples, "exit=left exact output for {frames} frames");
        mixed
    }

    #[test]
    fn shutdown_preserves_complete_320_frame_window() {
        assert_eq!(single_source_stream(320).len(), 320);
    }

    #[test]
    fn shutdown_preserves_exact_321_frame_tail() {
        assert_eq!(single_source_stream(321).len(), 321);
    }

    #[test]
    fn shutdown_preserves_exact_1000_frame_tail() {
        assert_eq!(single_source_stream(1000).len(), 1000);
    }

    #[test]
    fn shutdown_preserves_audio_shorter_than_one_window() {
        assert_eq!(single_source_stream(37).len(), 37);
    }

    #[test]
    fn shutdown_sums_320_frames_in_either_source_order() {
        for order in [[Source::System, Source::Microphone], [Source::Microphone, Source::System]] {
            let mut mixer = Mixer::new(MixGains::default());
            let start_ns = 2_000_000_000_i64;
            for source in order {
                let samples = if source == Source::System { 0.25_f32 } else { 0.5_f32 };
                mixer.push(&CapturePacket {
                    source,
                    start_ns,
                    samples: vec![samples; 320],
                });
            }
            assert_eq!(drain(&mut mixer, start_ns + window_ns()), vec![0.75_f32; 320]);
        }
    }

    #[test]
    fn shutdown_sums_1000_frames_in_either_source_order() {
        for order in [[Source::System, Source::Microphone], [Source::Microphone, Source::System]] {
            let mut mixer = Mixer::new(MixGains::default());
            let start_ns = 3_000_000_000_i64;
            for source in order {
                let samples = if source == Source::System { 0.25_f32 } else { 0.5_f32 };
                mixer.push(&CapturePacket { source, start_ns, samples: vec![samples; 1000] });
            }
            assert_eq!(drain(&mut mixer, start_ns + samples_to_ns(1000)), vec![0.75_f32; 1000]);
        }
    }

    #[test]
    fn windows_wait_for_the_jitter_buffer_while_capturing() {
        let start_ns = 10_000_000_000_i64;
        let mut mixer = Mixer::new(MixGains::default());
        mixer.push(&CapturePacket { source: Source::System, start_ns, samples: vec![0.5; 320] });
        // Window ends at start + 20 ms; it is only emitted once now >= end + jitter.
        let early = start_ns + window_ns() + JITTER_NS - 1;
        assert!(mixer.mix_available(early, false, false).is_empty());
        let ready = start_ns + window_ns() + JITTER_NS;
        assert_eq!(mixer.mix_available(ready, false, false), vec![vec![0.5_f32; 320]]);
    }

    #[test]
    fn gains_apply_before_mixing() {
        let start_ns = 5_000_000_000_i64;
        let mut mixer = Mixer::new(MixGains { system: 0.5, microphone: 0.5 });
        mixer.push(&CapturePacket { source: Source::System, start_ns, samples: vec![0.4; 320] });
        mixer.push(&CapturePacket { source: Source::Microphone, start_ns, samples: vec![0.4; 320] });
        let mixed = drain(&mut mixer, start_ns + window_ns());
        assert!(mixed.iter().all(|sample| (*sample - 0.4).abs() < 1e-6));
    }

    #[test]
    fn peak_above_one_is_normalised() {
        let start_ns = 6_000_000_000_i64;
        let mut mixer = Mixer::new(MixGains::default());
        mixer.push(&CapturePacket { source: Source::System, start_ns, samples: vec![0.8; 320] });
        mixer.push(&CapturePacket { source: Source::Microphone, start_ns, samples: vec![0.8; 320] });
        let mixed = drain(&mut mixer, start_ns + window_ns());
        assert!(mixed.iter().all(|sample| sample.abs() <= 1.0));
        let peak = mixed.iter().fold(0.0_f32, |acc, value| acc.max(value.abs()));
        assert!((peak - 1.0).abs() < 1e-6, "peak was {peak}");
    }

    #[test]
    fn non_finite_samples_are_sanitised() {
        let start_ns = 7_000_000_000_i64;
        let mut samples = vec![0.0_f32; 320];
        samples[0] = f32::NAN;
        samples[1] = f32::INFINITY;
        samples[2] = f32::NEG_INFINITY;
        samples[3] = 0.5;
        let mut mixer = Mixer::new(MixGains::default());
        mixer.push(&CapturePacket { source: Source::System, start_ns, samples });
        let mixed = drain(&mut mixer, start_ns + window_ns());
        assert!(mixed.iter().all(|value| value.is_finite()));
        assert_eq!(&mixed[..4], &[0.0, 1.0, -1.0, 0.5]);
    }

    #[test]
    fn missing_source_frames_are_counted_and_reported() {
        let start_ns = 8_000_000_000_i64;
        let mut mixer = Mixer::new(MixGains::default());
        mixer.push(&CapturePacket { source: Source::System, start_ns, samples: vec![0.25; 320] });
        let mixed = drain(&mut mixer, start_ns + window_ns());
        assert_eq!(mixed, vec![0.25_f32; 320]);
        let coverage = mixer.coverage();
        assert_eq!(coverage.missing_system_frames, 0);
        assert_eq!(coverage.missing_microphone_frames, 320);
        let warning = coverage.gap_warning().expect("warning");
        assert!(warning.starts_with("⚠️ Audio macOS: se rellenaron huecos de captura"));
        assert!(warning.contains("micrófono=0.02s"));
        assert!(MixCoverage::default().gap_warning().is_none());
    }

    #[test]
    fn mixer_never_emits_windows_without_any_covered_frames() {
        let mut mixer = Mixer::new(MixGains::default());
        assert!(mixer.mix_available(1_000, true, true).is_empty());
    }
}

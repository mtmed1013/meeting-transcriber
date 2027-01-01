//! Fixed 50 ms windows over the capture timeline: the average of both sources, with silence for
//! the one that is missing (`Timeline`, `emit_until` and the closing flush of `windows_audio.py`).

use crate::SAMPLE_RATE;
use crate::capture::buffer::samples_to_ns;
use crate::capture::frame::CapturePacket;
use crate::capture::mixer::{MixCoverage, SourcePair};
use crate::clock::seconds_to_ns;

/// Frames of one mixed window and of one recorded block (50 ms at 16 kHz).
pub const WINDOW_FRAMES: usize = SAMPLE_RATE / 20;
/// Latency added to the device buffer before a window is mixed, in seconds.
pub const EXTRA_JITTER_SECONDS: f64 = 0.2;

/// One mixed window and the monotonic time of its first sample.
#[derive(Debug, Clone, PartialEq)]
pub struct MixedWindow {
    pub start_ns: i64,
    pub samples: Vec<f32>,
}

/// Averages both sources. Pure.
pub fn average(system: &[f32], microphone: &[f32]) -> Vec<f32> {
    system.iter().zip(microphone).map(|(system, microphone)| (microphone + system) * 0.5).collect()
}

/// Aligns both sources on the capture timeline and emits consecutive windows.
#[derive(Debug)]
pub struct WindowMixer {
    sources: SourcePair,
    next_ns: i64,
    jitter_ns: i64,
}

impl WindowMixer {
    /// Starts the timeline at `start_ns`; `buffer_seconds` is the device buffer length.
    pub fn new(start_ns: i64, buffer_seconds: f64) -> Self {
        Self {
            sources: SourcePair::default(),
            next_ns: start_ns,
            jitter_ns: seconds_to_ns(buffer_seconds + EXTRA_JITTER_SECONDS),
        }
    }

    /// Buffers one recorded block.
    pub fn push(&mut self, packet: &CapturePacket) {
        self.sources.push(packet);
    }

    /// Mixes every window older than the jitter margin.
    pub fn mix_ready(&mut self, now_ns: i64) -> Vec<MixedWindow> {
        self.mix_until(now_ns - self.jitter_ns)
    }

    /// Mixes the rest at shutdown, padding the last partial window with silence.
    pub fn mix_remaining(&mut self, now_ns: i64) -> Vec<MixedWindow> {
        match self.sources.end_ns() {
            Some(end_ns) => self.mix_until(end_ns.min(now_ns) + samples_to_ns(WINDOW_FRAMES)),
            None => Vec::new(),
        }
    }

    /// Mixes every window that ends at or before `deadline_ns`; empty windows are skipped.
    fn mix_until(&mut self, deadline_ns: i64) -> Vec<MixedWindow> {
        let mut windows = Vec::new();
        while self.next_ns + samples_to_ns(WINDOW_FRAMES) <= deadline_ns {
            let start_ns = self.next_ns;
            if let Some((system, microphone)) = self.sources.read_window(start_ns, WINDOW_FRAMES) {
                windows.push(MixedWindow { start_ns, samples: average(&system, &microphone) });
            }
            self.next_ns += samples_to_ns(WINDOW_FRAMES);
        }
        windows
    }

    /// Zero-filled frames per source since the previous call.
    pub fn take_coverage(&mut self) -> MixCoverage {
        self.sources.take_coverage()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::buffer::TimestampedAudioBuffer;
    use crate::capture::frame::Source;

    const START_NS: i64 = 5_000_000_000;
    const WINDOW_NS: i64 = 50_000_000;
    const JITTER_NS: i64 = 1_200_000_000;

    fn packet(source: Source, offset_samples: usize, samples: Vec<f32>) -> CapturePacket {
        CapturePacket { source, start_ns: START_NS + samples_to_ns(offset_samples), samples }
    }

    #[test]
    fn timeline_preserves_offsets_and_the_partial_tail() {
        let mut timeline = TimestampedAudioBuffer::new();
        timeline.append(START_NS + samples_to_ns(2), &[1.0; 3]);
        assert_eq!(timeline.read_window(START_NS, 4), (vec![0.0, 0.0, 1.0, 1.0], 2));
        assert_eq!(timeline.read_window(START_NS + samples_to_ns(4), 4), (vec![1.0, 0.0, 0.0, 0.0], 1));
    }

    #[test]
    fn a_window_waits_for_the_device_buffer_plus_the_extra_jitter() {
        let mut mixer = WindowMixer::new(START_NS, 1.0);
        mixer.push(&packet(Source::System, 0, vec![0.5; WINDOW_FRAMES]));
        assert!(mixer.mix_ready(START_NS + WINDOW_NS + JITTER_NS - 1).is_empty());
        let windows = mixer.mix_ready(START_NS + WINDOW_NS + JITTER_NS);
        assert_eq!(windows, [MixedWindow { start_ns: START_NS, samples: vec![0.25; WINDOW_FRAMES] }]);
    }

    #[test]
    fn both_sources_are_averaged_even_above_full_scale() {
        let mut mixer = WindowMixer::new(START_NS, 1.0);
        mixer.push(&packet(Source::System, 0, vec![1.5; WINDOW_FRAMES]));
        mixer.push(&packet(Source::Microphone, 0, vec![1.0; WINDOW_FRAMES]));
        let windows = mixer.mix_ready(START_NS + WINDOW_NS + JITTER_NS);
        assert_eq!(windows[0].samples, vec![1.25; WINDOW_FRAMES]);
        assert_eq!(mixer.take_coverage(), MixCoverage::default());
    }

    #[test]
    fn windows_without_any_audio_are_skipped_but_keep_the_timeline() {
        let mut mixer = WindowMixer::new(START_NS, 1.0);
        mixer.push(&packet(Source::Microphone, 2 * WINDOW_FRAMES, vec![1.0; WINDOW_FRAMES]));
        let windows = mixer.mix_ready(START_NS + 3 * WINDOW_NS + JITTER_NS);
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].start_ns, START_NS + 2 * WINDOW_NS);
        let missing = mixer.take_coverage();
        assert_eq!(missing.missing_system_frames, 3 * WINDOW_FRAMES);
        assert_eq!(missing.missing_microphone_frames, 2 * WINDOW_FRAMES);
        assert_eq!(mixer.take_coverage(), MixCoverage::default(), "the counters restart");
    }

    #[test]
    fn the_final_partial_window_is_padded_with_silence() {
        let mut mixer = WindowMixer::new(START_NS, 1.0);
        mixer.push(&packet(Source::System, 0, vec![1.0; WINDOW_FRAMES + 3]));
        let windows = mixer.mix_remaining(START_NS + 10 * WINDOW_NS);
        assert_eq!(windows.len(), 2);
        assert_eq!(windows[1].samples.len(), WINDOW_FRAMES);
        assert_eq!(&windows[1].samples[..4], &[0.5, 0.5, 0.5, 0.0]);
        assert!(mixer.mix_remaining(START_NS + 20 * WINDOW_NS).is_empty());
    }

    #[test]
    fn closing_never_mixes_past_the_present() {
        let mut mixer = WindowMixer::new(START_NS, 1.0);
        mixer.push(&packet(Source::System, 0, vec![1.0; 10 * WINDOW_FRAMES]));
        let windows = mixer.mix_remaining(START_NS + 2 * WINDOW_NS);
        assert_eq!(windows.last().unwrap().start_ns, START_NS + 2 * WINDOW_NS);
    }
}

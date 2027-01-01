//! Timestamped audio chunks used to align independent macOS sources (`_TimestampedAudioBuffer`).

use crate::SAMPLE_RATE;
use std::collections::VecDeque;

/// Nanoseconds per sample at 16 kHz (exact: 62 500 ns).
pub const NANOSECONDS_PER_SAMPLE: f64 = 1_000_000_000.0 / SAMPLE_RATE as f64;

/// Duration of `samples` samples in nanoseconds (rounded, like the Python helper).
pub fn samples_to_ns(samples: usize) -> i64 {
    (samples as f64 * NANOSECONDS_PER_SAMPLE).round() as i64
}

/// Ordered chunks `(start_ns, samples)` of one source.
#[derive(Debug, Default)]
pub struct TimestampedAudioBuffer {
    chunks: VecDeque<(i64, Vec<f32>)>,
}

impl TimestampedAudioBuffer {
    /// Empty buffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Start of the oldest chunk, if any.
    pub fn first_start_ns(&self) -> Option<i64> {
        self.chunks.front().map(|(start_ns, _)| *start_ns)
    }

    /// End of the newest chunk, if any.
    pub fn end_ns(&self) -> Option<i64> {
        self.chunks
            .back()
            .map(|(start_ns, samples)| *start_ns + samples_to_ns(samples.len()))
    }

    /// Appends one chunk; empty chunks are ignored, mirroring the Python buffer.
    pub fn append(&mut self, start_ns: i64, samples: &[f32]) {
        if !samples.is_empty() {
            self.chunks.push_back((start_ns, samples.to_vec()));
        }
    }

    /// Reads `frames` samples starting at `start_ns`, filling missing spans with zeros and
    /// returning `(window, covered_frames)`. Already-read spans before the window end are dropped.
    pub fn read_window(&mut self, start_ns: i64, frames: usize) -> (Vec<f32>, usize) {
        let end_ns = start_ns + samples_to_ns(frames);
        let mut output = vec![0.0_f32; frames];
        let mut covered = vec![false; frames];

        for (chunk_start_ns, samples) in &self.chunks {
            let chunk_end_ns = *chunk_start_ns + samples_to_ns(samples.len());
            if chunk_end_ns <= start_ns {
                continue;
            }
            if *chunk_start_ns >= end_ns {
                break;
            }
            let overlap_start_ns = start_ns.max(*chunk_start_ns);
            let overlap_end_ns = end_ns.min(chunk_end_ns);
            let output_start = ns_to_samples(overlap_start_ns - start_ns);
            let sample_start = ns_to_samples(overlap_start_ns - *chunk_start_ns);
            let mut count = ns_to_samples(overlap_end_ns - overlap_start_ns);
            let max_count = (frames as i64 - output_start)
                .min(samples.len() as i64 - sample_start);
            count = count.min(max_count);
            if count > 0 {
                let (output_start, sample_start, count) =
                    (output_start as usize, sample_start as usize, count as usize);
                output[output_start..output_start + count]
                    .copy_from_slice(&samples[sample_start..sample_start + count]);
                covered[output_start..output_start + count].fill(true);
            }
        }

        self.discard_before(end_ns);
        (output, covered.iter().filter(|flag| **flag).count())
    }

    /// Drops everything before `cutoff_ns`, trimming a straddling chunk's leading samples.
    pub fn discard_before(&mut self, cutoff_ns: i64) {
        while let Some((start_ns, samples)) = self.chunks.front() {
            let end_ns = *start_ns + samples_to_ns(samples.len());
            if end_ns <= cutoff_ns {
                self.chunks.pop_front();
                continue;
            }
            if *start_ns < cutoff_ns {
                let drop = ns_to_samples(cutoff_ns - *start_ns)
                    .clamp(0, samples.len() as i64) as usize;
                if drop > 0 {
                    let trimmed = samples[drop..].to_vec();
                    let new_start = *start_ns + samples_to_ns(drop);
                    self.chunks.pop_front();
                    self.chunks.push_front((new_start, trimmed));
                }
            }
            break;
        }
    }
}

/// Converts a nanosecond span to a sample count with Python's `round()` semantics.
fn ns_to_samples(ns: i64) -> i64 {
    (ns as f64 / NANOSECONDS_PER_SAMPLE).round() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn end_and_start_track_the_chunks() {
        let mut buffer = TimestampedAudioBuffer::new();
        assert_eq!(buffer.first_start_ns(), None);
        assert_eq!(buffer.end_ns(), None);
        buffer.append(1_000_000, &[0.1; 4]);
        buffer.append(1_250_000, &[0.2; 8]);
        assert_eq!(buffer.first_start_ns(), Some(1_000_000));
        assert_eq!(buffer.end_ns(), Some(1_250_000 + 8 * 62_500));
    }

    #[test]
    fn empty_chunks_are_ignored() {
        let mut buffer = TimestampedAudioBuffer::new();
        buffer.append(0, &[]);
        assert!(buffer.first_start_ns().is_none());
    }

    #[test]
    fn read_window_aligns_overlapping_chunks_and_reports_coverage() {
        let mut buffer = TimestampedAudioBuffer::new();
        buffer.append(0, &[1.0; 4]);
        buffer.append(samples_to_ns(2), &[2.0; 4]);
        let (window, covered) = buffer.read_window(0, 4);
        assert_eq!(window, vec![1.0, 1.0, 2.0, 2.0]);
        assert_eq!(covered, 4);
        let (empty, none_covered) = buffer.read_window(samples_to_ns(100), 4);
        assert_eq!(empty, vec![0.0; 4]);
        assert_eq!(none_covered, 0);
    }

    #[test]
    fn discard_before_trims_a_straddling_chunk() {
        let mut buffer = TimestampedAudioBuffer::new();
        buffer.append(0, &[1.0, 2.0, 3.0, 4.0]);
        buffer.discard_before(samples_to_ns(2));
        assert_eq!(buffer.first_start_ns(), Some(samples_to_ns(2)));
        let (window, covered) = buffer.read_window(samples_to_ns(2), 2);
        assert_eq!(window, vec![3.0, 4.0]);
        assert_eq!(covered, 2);
    }
}

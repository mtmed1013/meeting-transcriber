//! Cuts the packets of one endpoint into fixed blocks and emulates silence while it delivers none.
//!
//! WASAPI loopback sends no packets while nothing is playing. SoundCard hid that from the Python
//! worker by returning zeros; without them a quiet speaker would look like a stalled source.

use super::mixer::WINDOW_FRAMES;
use crate::capture::buffer::{NANOSECONDS_PER_SAMPLE, samples_to_ns};
use std::collections::VecDeque;

/// Time without packets before silence is emulated, in nanoseconds (two blocks).
pub const IDLE_NS: i64 = 100_000_000;

/// Mono samples waiting to form a block.
#[derive(Debug)]
pub struct BlockAssembler {
    samples: VecDeque<f32>,
    idle_since_ns: i64,
    emulating_silence: bool,
    max_silence_ns: i64,
}

impl BlockAssembler {
    /// Empty assembler for a stream opened at `now_ns`. Pauses longer than `max_silence_ns` (a
    /// suspended PC) are not filled, because the reader realigns its timeline after them.
    pub fn new(now_ns: i64, max_silence_ns: i64) -> Self {
        Self { samples: VecDeque::new(), idle_since_ns: now_ns, emulating_silence: false, max_silence_ns }
    }

    /// Appends one packet received at `now_ns`.
    pub fn push(&mut self, now_ns: i64, samples: &[f32]) {
        if self.emulating_silence {
            // Cover the pause up to this packet, or every pause would shift later audio.
            let pause_ns = now_ns - self.idle_since_ns;
            if pause_ns <= self.max_silence_ns {
                self.fill_silence(pause_ns - samples_to_ns(samples.len()));
            }
            self.emulating_silence = false;
        }
        self.samples.extend(samples);
        self.idle_since_ns = now_ns;
    }

    /// Next block of [`WINDOW_FRAMES`], adding silence for the time spent idle.
    pub fn take(&mut self, now_ns: i64) -> Option<Vec<f32>> {
        let idle_ns = now_ns - self.idle_since_ns;
        if self.samples.len() < WINDOW_FRAMES && idle_ns >= IDLE_NS {
            self.fill_silence(if idle_ns > self.max_silence_ns { samples_to_ns(WINDOW_FRAMES) } else { idle_ns });
            self.idle_since_ns = now_ns;
            self.emulating_silence = true;
        }
        (self.samples.len() >= WINDOW_FRAMES).then(|| self.samples.drain(..WINDOW_FRAMES).collect())
    }

    fn fill_silence(&mut self, duration_ns: i64) {
        let count = (duration_ns.max(0) as f64 / NANOSECONDS_PER_SAMPLE) as usize;
        self.samples.resize(self.samples.len() + count, 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX_SILENCE_NS: i64 = 1_500_000_000;

    #[test]
    fn packets_of_any_size_become_fixed_blocks_in_order() {
        let mut assembler = BlockAssembler::new(0, MAX_SILENCE_NS);
        assembler.push(0, &vec![0.25; WINDOW_FRAMES - 1]);
        assert_eq!(assembler.take(0), None);
        assembler.push(0, &vec![0.5; WINDOW_FRAMES + 1]);
        let first = assembler.take(0).unwrap();
        assert_eq!((first.len(), first[WINDOW_FRAMES - 2], first[WINDOW_FRAMES - 1]), (WINDOW_FRAMES, 0.25, 0.5));
        assert_eq!(assembler.take(0), Some(vec![0.5; WINDOW_FRAMES]));
        assert_eq!(assembler.take(0), None);
    }

    #[test]
    fn an_idle_endpoint_yields_silence_for_the_elapsed_time() {
        let mut assembler = BlockAssembler::new(0, MAX_SILENCE_NS);
        assembler.push(1_000, &[0.5; 10]);
        assert_eq!(assembler.take(1_000 + IDLE_NS - 1), None);
        let block = assembler.take(1_000 + IDLE_NS).unwrap();
        assert_eq!((block[9], block[10], block.len()), (0.5, 0.0, WINDOW_FRAMES));
        // 100 ms of silence is two blocks; the clock restarts afterwards.
        assert_eq!(assembler.take(1_000 + IDLE_NS), Some(vec![0.0; WINDOW_FRAMES]));
        assert_eq!(assembler.take(1_000 + IDLE_NS), None);
    }

    #[test]
    fn audio_after_a_pause_keeps_its_place_in_time() {
        let mut assembler = BlockAssembler::new(0, MAX_SILENCE_NS);
        assert!(assembler.take(IDLE_NS).is_some());
        assert!(assembler.take(IDLE_NS).is_some());
        // 50 ms later a 10 ms packet arrives: 40 ms of silence come before it.
        assembler.push(IDLE_NS + 50_000_000, &[1.0; 160]);
        let block = assembler.take(IDLE_NS + 50_000_000).unwrap();
        assert_eq!((block[639], block[640], block[799]), (0.0, 1.0, 1.0));
    }

    #[test]
    fn a_pause_that_realigns_the_reader_adds_a_single_silent_block() {
        let mut assembler = BlockAssembler::new(0, MAX_SILENCE_NS);
        let now_ns = 8 * 3_600 * 1_000_000_000;
        let blocks = std::iter::from_fn(|| assembler.take(now_ns)).take(1_000).count();
        assert_eq!(blocks, 1, "more silence would delay the audio that follows");
    }
}

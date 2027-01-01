//! Block/flush logic ported from `flush_buffer` in `meeting_transcriber.py`.
//! Pure over injected seams: transcriber, speaker detector, clock, log and event sink.

use crate::capture::buffer::samples_to_ns;
use crate::clock::{Clock, LogSink, seconds};
use crate::note;
use crate::protocol::{EventSink, GuiEvent, round_decimals};
use crate::speaker::SpeakerChangeDetector;
use crate::transcriber::{Transcriber, TranscriberError};
use crate::{BLOCK_SECONDS, SAMPLE_RATE};
use chrono::{DateTime, Local};
use std::path::Path;

/// Minimum audio (seconds) a Whisper block needs before transcription.
pub const WHISPER_MIN_SECONDS: f64 = 1.5;
/// Engine-name prefix that triggers the Whisper short-block rule.
pub const WHISPER_NAME_PREFIX: &str = "Whisper";
/// Log line when a short Whisper block is skipped (non-Windows).
pub const LOG_SHORT_AUDIO_SKIPPED: &str = "⚠️ Audio muy corto, se omite";
/// Log line before transcribing a block.
pub const LOG_TRANSCRIBING_PREFIX: &str = "🧠 Transcribiendo ";
/// Log line when text was saved.
pub const LOG_TEXT_SAVED: &str = "📝 Texto guardado";
/// Log line when the block had no speech.
pub const LOG_NO_SPEECH: &str = "⚠️ Sin voz o texto detectado en este bloque";
/// Log line when the engine is slower than the capture.
pub const LOG_LAGGING: &str = "⚠️ El motor procesa más lento que la captura; se está acumulando retraso";
/// Separator between processing time and pending audio in the progress log.
pub const LOG_PENDING_SEPARATOR: &str = "; audio pendiente=";

/// Platform-specific behaviour injected into the flush logic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Platform {
    pub is_windows: bool,
    pub speaker_markers: bool,
}

/// Everything a flush needs; borrowed so one session owns the state.
pub struct FlushDeps<'a> {
    pub transcriber: &'a dyn Transcriber,
    pub detector: &'a mut dyn SpeakerChangeDetector,
    pub clock: &'a dyn Clock,
    pub log: &'a dyn LogSink,
    pub events: &'a mut dyn EventSink,
    pub note_path: &'a Path,
    pub platform: Platform,
}

/// Audio that must be present before a Whisper block is transcribed (`1.5 s` of samples). Pure.
pub fn whisper_min_samples() -> usize {
    (SAMPLE_RATE as f64 * WHISPER_MIN_SECONDS) as usize
}

/// Seconds of audio represented by `samples`.
pub fn samples_seconds(samples: usize) -> f64 {
    samples as f64 / SAMPLE_RATE as f64
}

/// Target samples of one block.
pub const BLOCK_SAMPLES: usize = SAMPLE_RATE * BLOCK_SECONDS;

/// Accumulates audio into fixed-size blocks; pure, no I/O.
#[derive(Debug, Default)]
pub struct BlockAccumulator {
    samples: Vec<f32>,
}

impl BlockAccumulator {
    /// Creates an empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Samples currently buffered.
    pub fn buffered(&self) -> usize {
        self.samples.len()
    }

    /// Appends samples, returning every complete block of [`BLOCK_SAMPLES`] now available.
    pub fn push(&mut self, mut input: &[f32]) -> Vec<Vec<f32>> {
        let mut blocks = Vec::new();
        while !input.is_empty() {
            let take = (BLOCK_SAMPLES - self.samples.len()).min(input.len());
            self.samples.extend_from_slice(&input[..take]);
            input = &input[take..];
            if self.samples.len() == BLOCK_SAMPLES {
                blocks.push(std::mem::take(&mut self.samples));
            }
        }
        blocks
    }

    /// Takes the remaining partial block (possibly empty).
    pub fn take_tail(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.samples)
    }
}

/// One transcription block and the monotonic time of its first sample.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedBlock {
    pub start_ns: i64,
    pub samples: Vec<f32>,
}

/// [`BlockAccumulator`] that remembers when the audio of each block started.
#[derive(Debug, Default)]
pub struct TimedBlockAccumulator {
    blocks: BlockAccumulator,
    start_ns: i64,
}

impl TimedBlockAccumulator {
    /// Creates an empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends audio captured at `start_ns`, returning every complete block.
    pub fn push(&mut self, start_ns: i64, input: &[f32]) -> Vec<TimedBlock> {
        let buffered = self.blocks.buffered();
        if buffered == 0 {
            self.start_ns = start_ns;
        }
        let mut block_start_ns = self.start_ns;
        // Samples of `input` consumed when the current block completes.
        let mut consumed = BLOCK_SAMPLES - buffered;
        let blocks = self
            .blocks
            .push(input)
            .into_iter()
            .map(|samples| {
                let block = TimedBlock { start_ns: block_start_ns, samples };
                block_start_ns = start_ns + samples_to_ns(consumed);
                consumed += BLOCK_SAMPLES;
                block
            })
            .collect();
        self.start_ns = block_start_ns;
        blocks
    }

    /// Takes the remaining partial block, if any.
    pub fn take_tail(&mut self) -> Option<TimedBlock> {
        let samples = self.blocks.take_tail();
        (!samples.is_empty()).then_some(TimedBlock { start_ns: self.start_ns, samples })
    }
}

/// Applies the Whisper short-block rule. Returns `None` when the block must be skipped,
/// otherwise the audio to transcribe (zero-padded on Windows). Pure given `is_windows`.
pub fn prepare_block(audio: Vec<f32>, engine_name: &str, is_windows: bool) -> Option<Vec<f32>> {
    let short = audio.len() < whisper_min_samples();
    if short && engine_name.starts_with(WHISPER_NAME_PREFIX) {
        if is_windows {
            let mut padded = audio;
            padded.resize(whisper_min_samples(), 0.0);
            return Some(padded);
        }
        return None;
    }
    Some(audio)
}

/// Whether `elapsed` exceeds the audio duration of the block (lag warning). Pure.
pub fn is_lagging(elapsed_seconds: f64, audio_samples: usize) -> bool {
    elapsed_seconds > samples_seconds(audio_samples)
}

/// Builds the `block_saved` event fields. Pure.
pub fn block_saved_event(timestamp: &str, elapsed_seconds: f64, pending_seconds: f64) -> GuiEvent {
    GuiEvent::BlockSaved {
        timestamp: timestamp.to_string(),
        elapsed: round_decimals(elapsed_seconds),
        pending: round_decimals(pending_seconds),
    }
}

/// ISO timestamp (`%Y-%m-%dT%H:%M:%S`) for the block start (injected default `now`).
pub fn iso_timestamp(audio_time: Option<DateTime<Local>>, now: DateTime<Local>) -> String {
    audio_time.unwrap_or(now).format(note::ISO_TIMESTAMP_FORMAT).to_string()
}

/// Block time stamp for the note (`%H:%M:%S`).
pub fn block_time(audio_time: Option<DateTime<Local>>, now: DateTime<Local>) -> String {
    audio_time.unwrap_or(now).format(note::BLOCK_TIME_FORMAT).to_string()
}

/// Human-readable progress line `📊 {name}: {elapsed:.1}s de procesamiento; audio pendiente={pending:.1}s`.
pub fn progress_line(name: &str, elapsed_seconds: f64, pending_seconds: f64) -> String {
    format!(
        "📊 {name}: {elapsed_seconds:.1}s de procesamiento{LOG_PENDING_SEPARATOR}{pending_seconds:.1}s"
    )
}

/// Human-readable line before transcription `🧠 Transcribiendo {len:.1}s con {name}...`.
pub fn transcribing_line(audio_seconds: f64, name: &str) -> String {
    format!("{LOG_TRANSCRIBING_PREFIX}{audio_seconds:.1}s con {name}...")
}

/// Flushes one block of audio: transcribe, optionally mark a speaker change, append text,
/// log and emit `block_saved` when text was saved.
///
/// `pending_seconds` is the audio still buffered and awaiting transcription. `audio_time`
/// is the block start (`None` falls back to the clock's local now).
pub fn flush_block(
    deps: &mut FlushDeps<'_>,
    audio: Vec<f32>,
    pending_seconds: f64,
    audio_time: Option<DateTime<Local>>,
) -> Result<(), FlushError> {
    flush_block_with(deps, audio, &|| pending_seconds, audio_time)
}

/// [`flush_block`] that reads the pending audio after the transcription, for captures that keep
/// queueing audio meanwhile.
pub fn flush_block_with(
    deps: &mut FlushDeps<'_>,
    audio: Vec<f32>,
    pending_seconds: &dyn Fn() -> f64,
    audio_time: Option<DateTime<Local>>,
) -> Result<(), FlushError> {
    if audio.is_empty() {
        return Ok(());
    }
    let engine_name = deps.transcriber.name().to_string();
    let Some(audio) = prepare_block(audio, &engine_name, deps.platform.is_windows) else {
        deps.log.log(LOG_SHORT_AUDIO_SKIPPED);
        return Ok(());
    };

    let started = deps.clock.now_monotonic();
    deps.log.log(&transcribing_line(samples_seconds(audio.len()), &engine_name));
    let text = deps.transcriber.transcribe(&audio)?;
    let now = deps.clock.now_local();
    let timestamp = block_time(audio_time, now);

    let has_text = !text.trim().is_empty();
    if has_text && deps.platform.speaker_markers && deps.detector.speaker_changed(&audio) {
        note::append_text(deps.note_path, &timestamp, note::SPEAKER_CHANGE_MARKER)?;
    }
    if has_text {
        note::append_text(deps.note_path, &timestamp, &text)?;
        deps.log.log(LOG_TEXT_SAVED);
    } else {
        deps.log.log(LOG_NO_SPEECH);
    }

    let pending_seconds = pending_seconds();
    let elapsed = seconds(deps.clock.now_monotonic().saturating_duration_since(started));
    deps.log.log(&progress_line(&engine_name, elapsed, pending_seconds));
    if has_text {
        deps.events.emit(&block_saved_event(
            &iso_timestamp(audio_time, now),
            elapsed,
            pending_seconds,
        ))?;
    }
    if is_lagging(elapsed, audio.len()) {
        deps.log.log(LOG_LAGGING);
    }
    Ok(())
}

/// Errors from a flush: engine failure or note/event I/O.
#[derive(Debug, thiserror::Error)]
pub enum FlushError {
    /// The engine failed.
    #[error(transparent)]
    Engine(#[from] TranscriberError),
    /// Writing the note or an event failed.
    #[error("error de escritura: {0}")]
    Io(#[from] std::io::Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulator_emits_full_blocks_and_keeps_tail() {
        let mut acc = BlockAccumulator::new();
        let blocks = acc.push(&vec![0.5_f32; BLOCK_SAMPLES + 10]);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].len(), BLOCK_SAMPLES);
        assert_eq!(acc.buffered(), 10);
        assert_eq!(acc.take_tail().len(), 10);
        assert_eq!(acc.buffered(), 0);
    }

    #[test]
    fn accumulator_splits_across_small_pushes() {
        let mut acc = BlockAccumulator::new();
        let mut produced = 0;
        for _ in 0..BLOCK_SAMPLES {
            produced += acc.push(&[0.0]).len();
        }
        assert_eq!(produced, 1);
        assert_eq!(acc.buffered(), 0);
    }

    #[test]
    fn timed_blocks_have_a_fixed_size_and_start_at_their_first_sample() {
        // Same proportions as the Python test: packets of 8, 17 and 9 tenths of a block.
        const TENTH: usize = BLOCK_SAMPLES / 10;
        const TENTH_NS: i64 = 3_000_000_000;
        // The second packet comes after a two-tenth gap.
        let packets = [(0, 8), (10, 17), (27, 9)];
        let mut acc = TimedBlockAccumulator::new();
        let mut blocks = Vec::new();
        for (start, count) in packets {
            blocks.extend(acc.push(start * TENTH_NS, &vec![1.0; count * TENTH]));
        }
        blocks.extend(acc.take_tail());
        let summary: Vec<_> =
            blocks.iter().map(|block| (block.start_ns / TENTH_NS, block.samples.len() / TENTH)).collect();
        assert_eq!(summary, [(0, 10), (12, 10), (22, 10), (32, 4)]);
        assert_eq!(acc.take_tail(), None);
    }

    #[test]
    fn a_block_after_an_exact_boundary_starts_at_the_next_packet() {
        let mut acc = TimedBlockAccumulator::new();
        assert_eq!(acc.push(7, &vec![0.0; BLOCK_SAMPLES]).len(), 1);
        assert!(acc.push(99, &[0.0]).is_empty());
        assert_eq!(acc.take_tail().map(|block| block.start_ns), Some(99));
    }

    #[test]
    fn whisper_min_samples_is_one_and_a_half_seconds() {
        assert_eq!(whisper_min_samples(), 24_000);
    }

    #[test]
    fn short_whisper_block_is_skipped_on_non_windows() {
        assert_eq!(prepare_block(vec![0.0; 100], "Whisper small", false), None);
    }

    #[test]
    fn short_whisper_block_is_zero_padded_on_windows() {
        let padded = prepare_block(vec![0.1; 100], "Whisper small", true).expect("padded");
        assert_eq!(padded.len(), whisper_min_samples());
        assert_eq!(padded[99], 0.1);
        assert_eq!(padded[100], 0.0);
    }

    #[test]
    fn short_non_whisper_block_is_kept() {
        assert_eq!(prepare_block(vec![0.0; 100], "TinyASR", false).map(|a| a.len()), Some(100));
    }

    #[test]
    fn progress_and_transcribing_lines_use_one_decimal() {
        assert_eq!(
            progress_line("TinyASR", 1.25, 0.04),
            "📊 TinyASR: 1.2s de procesamiento; audio pendiente=0.0s"
        );
        assert_eq!(transcribing_line(30.0, "TinyASR"), "🧠 Transcribiendo 30.0s con TinyASR...");
    }

    #[test]
    fn lag_is_elapsed_greater_than_audio_duration() {
        assert!(is_lagging(2.0, 16_000));
        assert!(!is_lagging(1.0, 16_000));
    }

    #[test]
    fn block_saved_event_rounds_to_three_decimals() {
        assert_eq!(
            block_saved_event("2026-01-02T10:00:00", 1.23456, 0.0004),
            GuiEvent::BlockSaved {
                timestamp: "2026-01-02T10:00:00".into(),
                elapsed: 1.235,
                pending: 0.0,
            }
        );
    }
}

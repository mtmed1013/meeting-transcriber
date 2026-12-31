//! WAV smoke session: splits each file into 30 s blocks and runs them through the same
//! `flush_block` used by live capture. Pure orchestration over injected seams.

use crate::clock::{Clock, LogSink};
use crate::protocol::{EventSink, GuiEvent};
use crate::session::{FlushDeps, FlushError, Platform, flush_block, samples_seconds};
use crate::speaker::SpeakerChangeDetector;
use crate::transcriber::Transcriber;
use std::path::Path;

/// Collaborators for [`run_files`].
pub struct SmokeDeps<'a> {
    pub transcriber: &'a dyn Transcriber,
    pub detector: &'a mut dyn SpeakerChangeDetector,
    pub clock: &'a dyn Clock,
    pub log: &'a dyn LogSink,
    pub events: &'a mut dyn EventSink,
    pub platform: Platform,
}

/// Splits `samples` into consecutive blocks of [`crate::session::BLOCK_SAMPLES`]; the last one
/// keeps the partial tail. Pure.
pub fn split_into_blocks(samples: &[f32]) -> Vec<Vec<f32>> {
    samples
        .chunks(crate::session::BLOCK_SAMPLES)
        .map(<[f32]>::to_vec)
        .collect()
}

/// Transcribes every block of every file into `note_path`, then emits `stopping` and `finished`.
/// Each file is split independently so a tail never crosses files. `pending` reports the audio
/// that still follows each block in its file. WAV input is fully captured up front, so the
/// stdin listener cannot drop audio here; it only latches [`crate::stop::StopSignal`].
pub fn run_files(files: &[Vec<f32>], note_path: &Path, deps: &mut SmokeDeps<'_>) -> Result<(), FlushError> {
    for samples in files {
        let blocks = split_into_blocks(samples);
        let mut remaining = samples.len();
        for block in blocks {
            remaining -= block.len();
            let mut flush = FlushDeps {
                transcriber: deps.transcriber,
                detector: deps.detector,
                clock: deps.clock,
                log: deps.log,
                events: deps.events,
                note_path,
                platform: deps.platform,
            };
            flush_block(&mut flush, block, samples_seconds(remaining), None)?;
        }
    }
    deps.events.emit(&GuiEvent::Stopping)?;
    deps.events.emit(&GuiEvent::Finished { file_path: note_path.display().to_string() })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::BLOCK_SAMPLES;

    #[test]
    fn blocks_split_at_thirty_seconds_keeping_partial_tail() {
        let samples = vec![0.0_f32; BLOCK_SAMPLES * 2 + 5];
        let blocks = split_into_blocks(&samples);
        assert_eq!(blocks.iter().map(Vec::len).collect::<Vec<_>>(), [BLOCK_SAMPLES, BLOCK_SAMPLES, 5]);
    }

    #[test]
    fn empty_input_has_no_blocks() {
        assert!(split_into_blocks(&[]).is_empty());
    }
}

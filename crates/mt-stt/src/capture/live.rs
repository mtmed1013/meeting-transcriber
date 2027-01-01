//! Live capture session: mixes packets and feeds 30 s blocks through the shared flush logic.

use crate::capture::frame::CapturePacket;
use crate::capture::mixer::{MixCoverage, MixGains, Mixer};
use crate::clock::{Clock, LogSink};
use crate::protocol::EventSink;
use crate::session::{
    BlockAccumulator, FlushDeps, FlushError, Platform, flush_block, samples_seconds,
};
use crate::speaker::SpeakerChangeDetector;
use crate::transcriber::Transcriber;
use std::path::Path;

/// Final banner printed when the session ends.
pub const LOG_FINALIZED: &str = "\n🛑 Reunión finalizada";
/// Prefix of the "saving to" banner.
pub const LOG_SAVING_TO_PREFIX: &str = "📂 Guardando en: ";

/// Collaborators needed to flush blocks during a live session.
pub struct LiveDeps<'a> {
    pub transcriber: &'a dyn Transcriber,
    pub detector: &'a mut dyn SpeakerChangeDetector,
    pub clock: &'a dyn Clock,
    pub log: &'a dyn LogSink,
    pub events: &'a mut dyn EventSink,
    pub note_path: &'a Path,
    pub platform: Platform,
}

/// Mixer + block accumulator + flush logic for a live capture.
pub struct LiveSession {
    mixer: Mixer,
    accumulator: BlockAccumulator,
}

impl LiveSession {
    /// Creates an empty live session with the given mixing gains.
    pub fn new(gains: MixGains) -> Self {
        Self { mixer: Mixer::new(gains), accumulator: BlockAccumulator::new() }
    }

    /// Buffers one captured packet.
    pub fn push_packet(&mut self, packet: &CapturePacket) {
        self.mixer.push(packet);
    }

    /// Audio buffered in the current (incomplete) transcription block, in seconds.
    pub fn buffered_seconds(&self) -> f64 {
        samples_seconds(self.accumulator.buffered())
    }

    /// Coverage gaps observed so far.
    pub fn coverage(&self) -> MixCoverage {
        self.mixer.coverage()
    }

    /// Mixes ready windows into 30 s blocks and flushes every complete block.
    /// Returns the number of blocks flushed. Pure over the injected seams.
    pub fn pump(
        &mut self,
        now_ns: i64,
        flush_all: bool,
        flush_tail: bool,
        deps: &mut LiveDeps<'_>,
    ) -> Result<usize, FlushError> {
        let windows = self.mixer.mix_available(now_ns, flush_all, flush_tail);
        let mut flushed = 0;
        for window in windows {
            for block in self.accumulator.push(&window) {
                let pending_seconds = self.buffered_seconds();
                let mut flush = FlushDeps {
                    transcriber: deps.transcriber,
                    detector: deps.detector,
                    clock: deps.clock,
                    log: deps.log,
                    events: deps.events,
                    note_path: deps.note_path,
                    platform: deps.platform,
                };
                flush_block(&mut flush, block, pending_seconds, None)?;
                flushed += 1;
            }
        }
        Ok(flushed)
    }

    /// Flushes the remaining partial block at shutdown (the Python "último bloque").
    pub fn finish(&mut self, deps: &mut LiveDeps<'_>) -> Result<(), FlushError> {
        let tail = self.accumulator.take_tail();
        if tail.is_empty() {
            return Ok(());
        }
        deps.log.log(&format!(
            "🧠 Transcribiendo el último bloque de {:.1}s...",
            samples_seconds(tail.len())
        ));
        let mut flush = FlushDeps {
            transcriber: deps.transcriber,
            detector: deps.detector,
            clock: deps.clock,
            log: deps.log,
            events: deps.events,
            note_path: deps.note_path,
            platform: deps.platform,
        };
        flush_block(&mut flush, tail, 0.0, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::buffer::samples_to_ns;
    use crate::capture::frame::Source;
    use crate::clock::RecordingLog;
    use crate::protocol::GuiEvent;
    use crate::session::{BLOCK_SAMPLES, Platform};
    use crate::speaker::NoSpeakerChanges;
    use crate::transcriber::{Transcriber, TranscriberError};
    use std::cell::RefCell;
    use std::io;
    use std::path::PathBuf;

    struct FixedEngine {
        calls: RefCell<Vec<usize>>,
    }

    impl Transcriber for FixedEngine {
        fn name(&self) -> &str {
            "TinyASR"
        }
        fn transcribe(&self, audio: &[f32]) -> Result<String, TranscriberError> {
            self.calls.borrow_mut().push(audio.len());
            Ok(format!("block-{}", audio.len()))
        }
    }

    #[derive(Default)]
    struct Events(Vec<GuiEvent>);

    impl EventSink for Events {
        fn emit(&mut self, event: &GuiEvent) -> io::Result<()> {
            self.0.push(event.clone());
            Ok(())
        }
    }

    #[test]
    fn pump_flushes_a_full_thirty_second_block_and_finish_flushes_the_tail() {
        let engine = FixedEngine { calls: RefCell::new(Vec::new()) };
        let mut detector = NoSpeakerChanges;
        let clock = crate::clock::SystemClock;
        let log = RecordingLog::new();
        let mut events = Events::default();
        let dir = tempfile::tempdir().unwrap();
        let note_path: PathBuf = dir.path().join("nota.md");
        crate::note::write_header(&note_path, &chrono::Local::now()).unwrap();

        let mut deps = LiveDeps {
            transcriber: &engine,
            detector: &mut detector,
            clock: &clock,
            log: &log,
            events: &mut events,
            note_path: &note_path,
            platform: Platform { is_windows: false, speaker_markers: false },
        };
        let mut session = LiveSession::new(MixGains::default());
        let start_ns = 1_000_000_000_i64;
        // 30 s of system audio plus 100 extra samples, delivered as one window each 20 ms.
        let total = BLOCK_SAMPLES + 100;
        session.push_packet(&CapturePacket {
            source: Source::System,
            start_ns,
            samples: vec![0.1; total],
        });
        let flushed = session
            .pump(start_ns + samples_to_ns(total), true, true, &mut deps)
            .unwrap();
        assert_eq!(flushed, 1, "one complete 30 s block flushed");
        assert_eq!(engine.calls.borrow().as_slice(), &[BLOCK_SAMPLES]);
        assert!((session.buffered_seconds() - samples_seconds(100)).abs() < 1e-9);

        session.finish(&mut deps).unwrap();
        assert_eq!(engine.calls.borrow().as_slice(), &[BLOCK_SAMPLES, 100]);
        let saved = std::fs::read_to_string(&note_path).unwrap();
        assert!(saved.contains("block-480000"));
        assert!(saved.contains("block-100"));
        let block_events = events
            .0
            .iter()
            .filter(|event| matches!(event, GuiEvent::BlockSaved { .. }))
            .count();
        assert_eq!(block_events, 2);
        assert!(log.lines().iter().any(|line| line.contains("Transcribiendo el último bloque")));
    }
}

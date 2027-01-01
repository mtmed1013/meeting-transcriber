//! Shared test doubles: scripted engine, fake clock, recording event sink.

use chrono::{DateTime, Local, TimeZone};
use mt_stt::clock::{Clock, RecordingLog};
use mt_stt::protocol::{EventSink, GuiEvent};
use mt_stt::speaker::SpeakerChangeDetector;
use mt_stt::transcriber::{Transcriber, TranscriberError};
use std::cell::{Cell, RefCell};
use std::io;
use std::time::{Duration, Instant};

/// Engine that returns a fixed text and records the lengths it was called with.
pub struct FakeEngine {
    pub name: String,
    pub text: String,
    pub calls: RefCell<Vec<usize>>,
    pub fail: bool,
}

impl FakeEngine {
    pub fn new(name: &str, text: &str) -> Self {
        Self { name: name.into(), text: text.into(), calls: RefCell::new(Vec::new()), fail: false }
    }
}

impl Transcriber for FakeEngine {
    fn name(&self) -> &str {
        &self.name
    }
    fn transcribe(&self, audio: &[f32]) -> Result<String, TranscriberError> {
        self.calls.borrow_mut().push(audio.len());
        if self.fail {
            return Err(TranscriberError::Transcribe { engine: self.name.clone(), reason: "boom".into() });
        }
        Ok(self.text.clone())
    }
}

/// Clock whose monotonic time advances by `step` on every read after the first.
pub struct FakeClock {
    pub origin: Instant,
    pub reads: Cell<u32>,
    pub step: Duration,
    pub local: DateTime<Local>,
}

impl FakeClock {
    pub fn new(step: Duration) -> Self {
        Self {
            origin: Instant::now(),
            reads: Cell::new(0),
            step,
            local: Local.with_ymd_and_hms(2026, 1, 2, 12, 0, 0).single().unwrap(),
        }
    }
}

impl Clock for FakeClock {
    fn now_monotonic(&self) -> Instant {
        let reads = self.reads.get();
        self.reads.set(reads + 1);
        self.origin + self.step * reads
    }
    fn now_local(&self) -> DateTime<Local> {
        self.local
    }
}

/// Detector returning a fixed answer and counting calls.
pub struct FixedDetector {
    pub answer: bool,
    pub calls: Cell<u32>,
}

impl SpeakerChangeDetector for FixedDetector {
    fn speaker_changed(&mut self, _audio: &[f32]) -> bool {
        self.calls.set(self.calls.get() + 1);
        self.answer
    }
}

/// Event sink recording every event.
#[derive(Default)]
pub struct RecordingEvents {
    pub events: Vec<GuiEvent>,
}

impl EventSink for RecordingEvents {
    fn emit(&mut self, event: &GuiEvent) -> io::Result<()> {
        self.events.push(event.clone());
        Ok(())
    }
}

/// Log sink used by tests.
pub type Log = RecordingLog;

/// Snapshot of every line logged so far.
pub fn lines(log: &Log) -> Vec<String> {
    log.lines()
}

//! Test doubles for the Windows capture. Time is simulated, so no test sleeps.

use super::devices::{AudioBackend, DeviceNames, Endpoint, RecordedBlock, Recorder};
use super::mixer::WINDOW_FRAMES;
use super::reader::{CaptureSettings, ReaderEvent, ReaderEventKind, SourceReader};
use super::supervisor::{CaptureError, Readers};
use crate::capture::frame::Source;
use crate::clock::{LogSink, MonoClock, seconds_to_ns};
use std::cell::{Cell, RefCell};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

/// Supervisor ticks (100 simulated seconds) after which a capture is considered hung.
const MAX_TICKS: usize = 5_000;
/// Reader steps within one tick after which a reader is considered hung.
const MAX_STEPS_PER_TICK: usize = 1_000;

/// Shorthand for an [`Endpoint`].
pub fn endpoint(id: &str, name: &str) -> Endpoint {
    Endpoint { id: id.into(), name: name.into() }
}

/// Backend with a fixed answer per query. Opening an endpoint is a test failure.
pub struct StaticBackend {
    pub microphones: Result<Vec<Endpoint>, String>,
    pub speakers: Result<Vec<Endpoint>, String>,
    pub default_microphone: Result<Endpoint, String>,
    pub default_speaker: Result<Endpoint, String>,
}

impl Default for StaticBackend {
    fn default() -> Self {
        Self {
            microphones: Ok(Vec::new()),
            speakers: Ok(Vec::new()),
            default_microphone: Err("no default".into()),
            default_speaker: Err("no default".into()),
        }
    }
}

impl AudioBackend for StaticBackend {
    fn endpoints(&self, source: Source) -> Result<Vec<Endpoint>, String> {
        match source {
            Source::Microphone => self.microphones.clone(),
            Source::System => self.speakers.clone(),
        }
    }

    fn default_endpoint(&self, source: Source) -> Result<Endpoint, String> {
        match source {
            Source::Microphone => self.default_microphone.clone(),
            Source::System => self.default_speaker.clone(),
        }
    }

    fn open(&self, source: Source, id: &str, _buffer_seconds: f64) -> Result<Box<dyn Recorder + '_>, String> {
        panic!("{source:?} '{id}' must not be opened")
    }
}

/// Settings used by the tests: system defaults and a 1 s device buffer.
pub fn settings() -> CaptureSettings {
    CaptureSettings { names: DeviceNames::default(), buffer_seconds: 1.0 }
}

/// Clock moved by the tests, starting at zero.
#[derive(Default)]
pub struct SimClock(Cell<i64>);

impl SimClock {
    /// Current time in seconds.
    pub fn seconds(&self) -> f64 {
        self.0.get() as f64 / 1e9
    }

    /// Moves forward to `now_ns` (never back) and returns the time in seconds.
    pub fn advance_to(&self, now_ns: i64) -> f64 {
        self.0.set(self.0.get().max(now_ns));
        self.seconds()
    }
}

impl MonoClock for SimClock {
    fn now_ns(&self) -> i64 {
        self.0.get()
    }
}

/// What an endpoint does when it is opened or recorded.
pub enum Play {
    /// Delivers blocks with this constant value.
    Tone(f32),
    /// Delivers a block of this value after blocking for some seconds.
    Late(f32, f64),
    /// Returns an error.
    Fails,
    /// Never returns from the driver.
    Hangs,
}

/// Backend scripted by functions of the simulated time in seconds.
pub struct SimBackend {
    pub clock: SimClock,
    pub endpoints: fn(Source, f64) -> Vec<Endpoint>,
    pub default: fn(Source, f64) -> Result<Endpoint, String>,
    pub play: fn(f64, &str) -> Play,
    /// Reason why no reader can start, if any.
    pub unavailable: Option<&'static str>,
    pub openings: RefCell<Vec<(f64, String)>>,
    /// Set when the reader that just ran got stuck in the driver.
    pub hung: Cell<bool>,
}

impl Default for SimBackend {
    /// One microphone and one speaker, both delivering a full-scale tone.
    fn default() -> Self {
        fn only(source: Source) -> Endpoint {
            match source {
                Source::Microphone => endpoint("mic", "Mic"),
                Source::System => endpoint("speaker", "Audio remoto"),
            }
        }
        Self {
            clock: SimClock::default(),
            endpoints: |source, _| vec![only(source)],
            default: |source, _| Ok(only(source)),
            play: |_, _| Play::Tone(1.0),
            unavailable: None,
            openings: RefCell::default(),
            hung: Cell::new(false),
        }
    }
}

impl SimBackend {
    /// Endpoints opened successfully so far and when.
    pub fn opened(&self) -> Vec<(f64, String)> {
        self.openings.borrow().clone()
    }
}

const DRIVER_ERROR: &str = "AUDCLNT_E_DEVICE_INVALIDATED";

impl AudioBackend for SimBackend {
    fn endpoints(&self, source: Source) -> Result<Vec<Endpoint>, String> {
        Ok((self.endpoints)(source, self.clock.seconds()))
    }

    fn default_endpoint(&self, source: Source) -> Result<Endpoint, String> {
        (self.default)(source, self.clock.seconds())
    }

    fn open(&self, _source: Source, id: &str, _buffer_seconds: f64) -> Result<Box<dyn Recorder + '_>, String> {
        let now = self.clock.seconds();
        if matches!((self.play)(now, id), Play::Fails) {
            return Err(DRIVER_ERROR.into());
        }
        self.openings.borrow_mut().push((now, id.to_string()));
        Ok(Box::new(SimRecorder { backend: self, id: id.to_string() }))
    }
}

struct SimRecorder<'a> {
    backend: &'a SimBackend,
    id: String,
}

impl Recorder for SimRecorder<'_> {
    fn record(&mut self) -> Result<RecordedBlock, String> {
        let clock = &self.backend.clock;
        let value = match (self.backend.play)(clock.seconds(), &self.id) {
            Play::Tone(value) => value,
            Play::Late(value, seconds) => {
                clock.advance_to(clock.now_ns() + seconds_to_ns(seconds));
                value
            }
            Play::Fails => return Err(DRIVER_ERROR.into()),
            Play::Hangs => {
                // The simulation parks this reader, so what it returns is never used.
                self.backend.hung.set(true);
                return Ok(RecordedBlock::default());
            }
        };
        Ok(RecordedBlock { samples: vec![value; WINDOW_FRAMES], discontinuities: 0 })
    }
}

struct SimReader<'a> {
    source: Source,
    reader: SourceReader<'a>,
    due_ns: i64,
}

/// A reader that hung is never due again.
const NEVER: i64 = i64::MAX;

/// Runs the readers on the simulated clock, in order of their due time.
pub struct SimReaders<'a> {
    backend: &'a SimBackend,
    settings: &'a CaptureSettings,
    log: &'a dyn LogSink,
    sender: Sender<ReaderEvent>,
    readers: Vec<SimReader<'a>>,
    ticks: usize,
}

impl<'a> SimReaders<'a> {
    /// Creates the simulation and the channel with the events of its readers.
    pub fn new(
        backend: &'a SimBackend,
        settings: &'a CaptureSettings,
        log: &'a dyn LogSink,
    ) -> (Self, Receiver<ReaderEvent>) {
        let (sender, receiver) = mpsc::channel();
        (Self { backend, settings, log, sender, readers: Vec::new(), ticks: 0 }, receiver)
    }
}

impl Readers for SimReaders<'_> {
    fn start(&mut self, source: Source, generation: u32) -> Result<(), CaptureError> {
        let now_ns = self.backend.clock.now_ns();
        self.readers.retain(|reader| reader.source != source);
        if let Some(reason) = self.backend.unavailable {
            let kind = ReaderEventKind::Unavailable { reason: reason.into() };
            self.sender.send(ReaderEvent { source, generation, at_ns: now_ns, kind }).unwrap();
            return Ok(());
        }
        let reader =
            SourceReader::new(source, generation, self.backend, self.settings, self.log, self.sender.clone());
        self.readers.push(SimReader { source, reader, due_ns: now_ns });
        Ok(())
    }

    fn any_running(&self) -> bool {
        !self.readers.is_empty()
    }

    fn wait(&mut self, duration: Duration) {
        self.ticks += 1;
        assert!(self.ticks < MAX_TICKS, "the capture never stopped");
        let clock = &self.backend.clock;
        let end_ns = clock.now_ns() + duration.as_nanos() as i64;
        for _ in 0..MAX_STEPS_PER_TICK {
            let next = self.readers.iter_mut().min_by_key(|reader| reader.due_ns);
            let Some(next) = next.filter(|reader| reader.due_ns <= end_ns) else {
                clock.advance_to(end_ns);
                return;
            };
            clock.advance_to(next.due_ns);
            next.due_ns = next.reader.step(clock);
            if self.backend.hung.take() {
                next.due_ns = NEVER;
            }
        }
        panic!("a reader never let time pass");
    }

    fn close(&mut self) -> Vec<Source> {
        self.readers.drain(..).filter(|reader| reader.due_ns == NEVER).map(|reader| reader.source).collect()
    }
}

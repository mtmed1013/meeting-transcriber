//! Real reader threads. Each one connects to the audio system by itself, because COM is
//! initialised per thread, and is abandoned when the driver never returns.

use super::devices::AudioBackend;
use super::queue::WindowSender;
use super::reader::{CaptureSettings, ReaderEvent, ReaderEventKind, SourceReader, source_label};
use super::supervisor::{CaptureContext, CaptureError, Readers, run_capture};
use crate::capture::frame::Source;
use crate::clock::{LogSink, MonoClock, SystemMono};
use crate::stop::StopSignal;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

/// Connects to the audio system from the calling thread.
pub type Connect = fn() -> Result<Box<dyn AudioBackend>, String>;
/// Log shared by the capture threads.
pub type SharedLog = Arc<dyn LogSink + Send + Sync>;

/// Time given to all the readers to close.
pub const CLOSE_TIMEOUT: Duration = Duration::from_secs(3);
/// Longest sleep of a reader before checking whether it was cancelled.
pub const CANCEL_POLL: Duration = Duration::from_millis(20);

struct ReaderThread {
    source: Source,
    cancel: Arc<StopSignal>,
    /// Disconnects when the thread ends; nothing is ever sent.
    ended: Receiver<()>,
}

impl ReaderThread {
    /// Waits for the thread at most `timeout`; true when it ended.
    fn has_ended_within(&self, timeout: Duration) -> bool {
        matches!(self.ended.recv_timeout(timeout), Err(RecvTimeoutError::Disconnected))
    }
}

/// [`Readers`] that run on threads.
pub struct ThreadReaders {
    connect: Connect,
    settings: Arc<CaptureSettings>,
    log: SharedLog,
    events: Sender<ReaderEvent>,
    threads: Vec<ReaderThread>,
}

impl ThreadReaders {
    /// Creates the runner and the channel with the events of its readers.
    pub fn new(connect: Connect, settings: CaptureSettings, log: SharedLog) -> (Self, Receiver<ReaderEvent>) {
        let (events, receiver) = mpsc::channel();
        (Self { connect, settings: Arc::new(settings), log, events, threads: Vec::new() }, receiver)
    }
}

impl Readers for ThreadReaders {
    fn start(&mut self, source: Source, generation: u32) -> Result<(), CaptureError> {
        for replaced in self.threads.iter().filter(|thread| thread.source == source) {
            replaced.cancel.request();
        }
        let cancel = Arc::new(StopSignal::new());
        let (alive, ended) = mpsc::channel();
        let run = {
            let (cancel, settings, log) = (Arc::clone(&cancel), Arc::clone(&self.settings), Arc::clone(&self.log));
            let (connect, events) = (self.connect, self.events.clone());
            move || {
                let _alive: Sender<()> = alive;
                read_source(source, generation, connect, &settings, &*log, events, &cancel);
            }
        };
        std::thread::Builder::new()
            .name(format!("wasapi-{}", source_label(source)))
            .spawn(run)
            .map_err(|error| CaptureError::Interrupted(error.to_string()))?;
        self.threads.push(ReaderThread { source, cancel, ended });
        Ok(())
    }

    fn any_running(&self) -> bool {
        self.threads.iter().any(|thread| !thread.has_ended_within(Duration::ZERO))
    }

    fn wait(&mut self, duration: Duration) {
        std::thread::sleep(duration);
    }

    fn close(&mut self) -> Vec<Source> {
        for thread in &self.threads {
            thread.cancel.request();
        }
        let deadline = Instant::now() + CLOSE_TIMEOUT;
        self.threads
            .iter()
            .filter(|thread| !thread.has_ended_within(deadline.saturating_duration_since(Instant::now())))
            .map(|thread| thread.source)
            .collect()
    }
}

/// Body of a reader thread.
fn read_source(
    source: Source,
    generation: u32,
    connect: Connect,
    settings: &CaptureSettings,
    log: &dyn LogSink,
    events: Sender<ReaderEvent>,
    cancel: &StopSignal,
) {
    let backend = match connect() {
        Ok(backend) => backend,
        Err(reason) => {
            let kind = ReaderEventKind::Unavailable { reason };
            // Nobody listens once the capture closed.
            let _ = events.send(ReaderEvent { source, generation, at_ns: SystemMono.now_ns(), kind });
            return;
        }
    };
    let mut reader = SourceReader::new(source, generation, &*backend, settings, log, events);
    while !cancel.is_requested() {
        let due_ns = reader.step(&SystemMono);
        let wait_ns = (due_ns - SystemMono.now_ns()).max(0) as u64;
        sleep_unless_stopped(Duration::from_nanos(wait_ns), cancel);
    }
}

/// Sleeps for `duration`, or less when `stop` is requested.
pub fn sleep_unless_stopped(duration: Duration, stop: &StopSignal) {
    let deadline = Instant::now() + duration;
    while !stop.is_requested() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        std::thread::sleep(remaining.min(CANCEL_POLL));
    }
}

/// Captures both sources with reader threads until `stopped`.
pub fn capture(
    connect: Connect,
    settings: &CaptureSettings,
    log: &SharedLog,
    output: &WindowSender,
    stopped: &dyn Fn() -> bool,
    errors: &mut Vec<String>,
) -> Result<(), CaptureError> {
    let (mut readers, events) = ThreadReaders::new(connect, settings.clone(), Arc::clone(log));
    let context = CaptureContext {
        clock: &SystemMono,
        log: &**log,
        stopped,
        output,
        buffer_seconds: settings.buffer_seconds,
    };
    run_capture(&mut readers, &events, &context, errors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::windows::sim::settings;
    use crate::capture::windows::supervisor::SOURCES;

    struct NoLog;

    impl LogSink for NoLog {
        fn log(&self, _line: &str) {}
    }

    #[test]
    fn a_thread_that_cannot_connect_reports_it_and_ends() {
        let (mut readers, events) = ThreadReaders::new(|| Err("COM".into()), settings(), Arc::new(NoLog));
        for source in SOURCES {
            readers.start(source, 3).unwrap();
        }
        assert!(readers.close().is_empty());
        assert!(!readers.any_running());
        let mut reasons: Vec<_> =
            events.try_iter().map(|event| (event.source == Source::System, event.generation, event.kind)).collect();
        reasons.sort_by_key(|(is_system, ..)| *is_system);
        let unavailable = ReaderEventKind::Unavailable { reason: "COM".into() };
        assert_eq!(reasons, [(false, 3, unavailable.clone()), (true, 3, unavailable)]);
    }
}

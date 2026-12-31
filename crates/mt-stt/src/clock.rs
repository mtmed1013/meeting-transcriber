//! Injectable time sources and logging/event sinks shared by the worker modules.

use chrono::{DateTime, Local};
use std::cell::RefCell;
use std::time::{Duration, Instant};

/// Monotonic and wall-clock time, injectable for deterministic tests.
pub trait Clock {
    /// Monotonic instant used to measure elapsed processing time.
    fn now_monotonic(&self) -> Instant;
    /// Local wall-clock time used for note timestamps.
    fn now_local(&self) -> DateTime<Local>;
}

/// Real system clock.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_monotonic(&self) -> Instant {
        Instant::now()
    }
    fn now_local(&self) -> DateTime<Local> {
        Local::now()
    }
}

/// Seconds as f64 for a duration.
pub fn seconds(duration: Duration) -> f64 {
    duration.as_secs_f64()
}

/// Human-readable log sink (Spanish messages mirror the Python worker).
pub trait LogSink {
    /// Writes one human-readable line.
    fn log(&self, line: &str);
}

/// Log sink that records lines in memory (used by tests).
#[derive(Debug, Default)]
pub struct RecordingLog {
    lines: RefCell<Vec<String>>,
}

impl RecordingLog {
    /// Creates an empty recorder.
    pub fn new() -> Self {
        Self::default()
    }
    /// Returns a copy of all recorded lines.
    pub fn lines(&self) -> Vec<String> {
        self.lines.borrow().clone()
    }
}

impl LogSink for RecordingLog {
    fn log(&self, line: &str) {
        self.lines.borrow_mut().push(line.to_string());
    }
}

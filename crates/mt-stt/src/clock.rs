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

/// Monotonic nanoseconds source aligned with the macOS helper's host-clock timestamps
/// (same domain as Python's `time.monotonic_ns()`).
pub trait MonoClock {
    /// Monotonic time in nanoseconds.
    fn now_ns(&self) -> i64;
}

/// Real monotonic clock.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemMono;

impl MonoClock for SystemMono {
    #[cfg(unix)]
    fn now_ns(&self) -> i64 {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // The helper stamps packets with the host clock, which stops while the Mac sleeps.
        // CLOCK_MONOTONIC keeps counting on macOS, so it would drift after every sleep.
        #[cfg(target_os = "macos")]
        const CLOCK: libc::clockid_t = libc::CLOCK_UPTIME_RAW;
        #[cfg(not(target_os = "macos"))]
        const CLOCK: libc::clockid_t = libc::CLOCK_MONOTONIC;
        // SAFETY: `ts` is a valid, writable timespec for the whole call.
        unsafe {
            libc::clock_gettime(CLOCK, &mut ts);
        }
        ts.tv_sec * 1_000_000_000 + ts.tv_nsec
    }

    #[cfg(not(unix))]
    fn now_ns(&self) -> i64 {
        // Wall-clock time would jump with every clock adjustment.
        static ORIGIN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        ORIGIN.get_or_init(Instant::now).elapsed().as_nanos() as i64
    }
}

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

/// Nanoseconds in `seconds`, rounded to the nearest integer.
pub fn seconds_to_ns(seconds: f64) -> i64 {
    (seconds * 1e9).round() as i64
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

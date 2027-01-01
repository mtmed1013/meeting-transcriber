//! Queue of mixed windows between the capture and the transcription, which counts its audio.

use super::mixer::MixedWindow;
use crate::session::samples_seconds;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

#[derive(Debug, Default)]
struct QueueState {
    samples: AtomicUsize,
    closed: AtomicBool,
}

/// Capture side. Dropping it marks the capture as finished.
#[derive(Debug)]
pub struct WindowSender {
    sender: Sender<MixedWindow>,
    state: Arc<QueueState>,
}

/// Transcription side.
#[derive(Debug)]
pub struct WindowReceiver {
    receiver: Receiver<MixedWindow>,
    state: Arc<QueueState>,
}

/// The capture finished and its queue is empty.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Drained;

/// Creates a connected, empty queue.
pub fn window_queue() -> (WindowSender, WindowReceiver) {
    let (sender, receiver) = mpsc::channel();
    let state = Arc::new(QueueState::default());
    (WindowSender { sender, state: Arc::clone(&state) }, WindowReceiver { receiver, state })
}

impl QueueState {
    fn seconds(&self) -> f64 {
        samples_seconds(self.samples.load(Ordering::SeqCst))
    }
}

impl WindowSender {
    /// Queues one window; it is dropped when nobody is transcribing anymore.
    pub fn send(&self, window: MixedWindow) {
        let count = window.samples.len();
        self.state.samples.fetch_add(count, Ordering::SeqCst);
        if self.sender.send(window).is_err() {
            self.state.samples.fetch_sub(count, Ordering::SeqCst);
        }
    }

    /// Queued audio, in seconds.
    pub fn queued_seconds(&self) -> f64 {
        self.state.seconds()
    }
}

impl Drop for WindowSender {
    fn drop(&mut self) {
        self.state.closed.store(true, Ordering::SeqCst);
    }
}

impl WindowReceiver {
    /// Waits for a window at most `timeout`; `Ok(None)` means that none arrived in time.
    pub fn receive(&self, timeout: Duration) -> Result<Option<MixedWindow>, Drained> {
        match self.receiver.recv_timeout(timeout) {
            Ok(window) => {
                self.state.samples.fetch_sub(window.samples.len(), Ordering::SeqCst);
                Ok(Some(window))
            }
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(Drained),
        }
    }

    /// Queued audio, in seconds.
    pub fn queued_seconds(&self) -> f64 {
        self.state.seconds()
    }

    /// Whether the capture already finished, even if windows remain.
    pub fn capture_finished(&self) -> bool {
        self.state.closed.load(Ordering::SeqCst)
    }
}

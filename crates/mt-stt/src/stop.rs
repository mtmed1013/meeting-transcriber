//! Stop-once signal shared by the stdin listener and the session loop.

use std::sync::atomic::{AtomicBool, Ordering};

/// Latched stop request; only the first call to [`StopSignal::request`] reports a transition.
#[derive(Debug, Default)]
pub struct StopSignal {
    requested: AtomicBool,
}

impl StopSignal {
    /// Creates an un-requested signal.
    pub fn new() -> Self {
        Self::default()
    }

    /// Latches the stop. Returns true only on the first request.
    pub fn request(&self) -> bool {
        !self.requested.swap(true, Ordering::SeqCst)
    }

    /// Whether a stop has been requested.
    pub fn is_requested(&self) -> bool {
        self.requested.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_request_transitions_and_later_requests_do_not() {
        let signal = StopSignal::new();
        assert!(!signal.is_requested());
        assert!(signal.request());
        assert!(signal.is_requested());
        assert!(!signal.request());
    }
}

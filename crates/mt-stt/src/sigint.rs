//! Ctrl+C counter shared by the live captures.

use std::sync::atomic::{AtomicU64, Ordering};

static SIGINT_COUNT: AtomicU64 = AtomicU64::new(0);

/// Number of Ctrl+C presses received since the handler was installed.
pub fn sigint_count() -> u64 {
    SIGINT_COUNT.load(Ordering::SeqCst)
}

#[cfg(any(unix, windows))]
extern "C" fn on_sigint(_signal: i32) {
    SIGINT_COUNT.fetch_add(1, Ordering::SeqCst);
    // Windows restores the default action, which ends the process, after each delivery.
    #[cfg(windows)]
    install_sigint_handler();
}

/// Installs the handler that counts Ctrl+C instead of ending the process.
#[cfg(any(unix, windows))]
pub fn install_sigint_handler() {
    // SAFETY: the handler only touches an atomic and, on Windows, installs itself again.
    unsafe {
        libc::signal(libc::SIGINT, on_sigint as *const () as libc::sighandler_t);
    }
}

/// No-op on platforms without signals.
#[cfg(not(any(unix, windows)))]
pub fn install_sigint_handler() {}

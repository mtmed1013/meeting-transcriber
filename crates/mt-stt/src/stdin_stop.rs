//! stdin STOP listener: a `STOP` line (trimmed, case-sensitive) or EOF requests a graceful stop once.

use std::io::BufRead;

/// Line that requests a graceful stop (compared after trimming surrounding whitespace).
pub const STOP_LINE: &str = "STOP";

/// Reads lines until a STOP line or EOF/read error, then invokes `on_stop` exactly once.
/// Lines after the stop are never read. Other lines are ignored.
pub fn listen_for_stop<R: BufRead>(reader: &mut R, mut on_stop: impl FnMut()) {
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) if line.trim() == STOP_LINE => break,
            Ok(_) => {}
        }
    }
    on_stop();
}

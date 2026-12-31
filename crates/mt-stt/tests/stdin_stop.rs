//! stdin STOP listener: stop-once semantics over an arbitrary `BufRead`.

use mt_stt::stdin_stop::listen_for_stop;
use std::io::Cursor;

fn run(input: &str) -> (usize, usize) {
    let mut reader = Cursor::new(input.as_bytes().to_vec());
    let mut stops = 0;
    listen_for_stop(&mut reader, || stops += 1);
    let consumed = reader.position() as usize;
    (stops, consumed)
}

#[test]
fn padded_stop_line_triggers_once_and_stops_reading() {
    let input = "status\n  STOP  \nnever read\n";
    let (stops, consumed) = run(input);
    assert_eq!(stops, 1);
    assert_eq!(consumed, "status\n  STOP  \n".len());
}

#[test]
fn stop_match_is_case_sensitive() {
    let (stops, _) = run("stop\nSTOPPING\nSTOP\n");
    assert_eq!(stops, 1);
}

#[test]
fn other_lines_are_ignored_then_eof_triggers_once() {
    let (stops, consumed) = run("hello\nworld\n");
    assert_eq!(stops, 1);
    assert_eq!(consumed, "hello\nworld\n".len());
}

#[test]
fn empty_input_eof_triggers_exactly_once() {
    assert_eq!(run("").0, 1);
}

#[test]
fn stop_is_never_invoked_twice_even_with_repeated_stop_lines() {
    assert_eq!(run("STOP\nSTOP\nSTOP\n").0, 1);
}

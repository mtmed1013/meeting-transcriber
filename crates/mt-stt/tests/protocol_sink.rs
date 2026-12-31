//! Event sink and stream routing through the public protocol API.

use mt_stt::protocol::{EventSink, GuiEvent, JsonLineSink, NullSink};

#[test]
fn null_sink_accepts_events_silently() {
    let mut sink = NullSink;
    assert!(sink.emit(&GuiEvent::Stopping).is_ok());
}

#[test]
fn json_sink_writes_lines_to_vec_writer() {
    let mut sink = JsonLineSink::new(true, Vec::new());
    sink.emit(&GuiEvent::Finished { file_path: "/v/a.md".into() }).unwrap();
    let bytes = sink.into_inner();
    assert_eq!(
        String::from_utf8(bytes).unwrap(),
        "{\"event\":\"finished\",\"file_path\":\"/v/a.md\"}\n"
    );
}

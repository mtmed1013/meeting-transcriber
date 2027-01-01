//! `--list-devices`: one JSON line with the device names, in the format of `windows_audio.py`.

use super::devices::{AudioBackend, unique_names};
use crate::capture::frame::Source;
use crate::clock::LogSink;

/// Names of the available devices; `error` explains why both lists are empty.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeviceListing {
    pub microphones: Vec<String>,
    pub speakers: Vec<String>,
    pub error: Option<String>,
}

/// Lists the devices without opening any. A failure is logged and becomes part of the listing.
pub fn list_devices(
    connect: impl FnOnce() -> Result<Box<dyn AudioBackend>, String>,
    log: &dyn LogSink,
) -> DeviceListing {
    let names = |backend: &dyn AudioBackend, source| {
        backend.endpoints(source).map(|endpoints| unique_names(&endpoints))
    };
    let listing = connect().and_then(|backend| {
        Ok(DeviceListing {
            microphones: names(&*backend, Source::Microphone)?,
            speakers: names(&*backend, Source::System)?,
            error: None,
        })
    });
    listing.unwrap_or_else(|error| {
        log.log(&format!("⚠️ No se pudieron listar dispositivos de audio: {error}"));
        DeviceListing { error: Some(error), ..DeviceListing::default() }
    })
}

/// JSON line with the separators and ASCII escapes of Python's `json.dumps`, which a console
/// code page cannot break. Pure.
pub fn listing_json(listing: &DeviceListing) -> String {
    let list = |names: &[String]| names.iter().map(|name| ascii_json(name)).collect::<Vec<_>>().join(", ");
    let error = listing.error.as_ref().map(|error| format!(", \"error\": {}", ascii_json(error)));
    format!(
        "{{\"microphones\": [{}], \"speakers\": [{}]{}}}",
        list(&listing.microphones),
        list(&listing.speakers),
        error.unwrap_or_default()
    )
}

/// JSON string literal in which everything but printable ASCII is escaped.
fn ascii_json(text: &str) -> String {
    let quoted = serde_json::Value::from(text).to_string();
    let mut escaped = String::with_capacity(quoted.len());
    for letter in quoted.chars() {
        if matches!(letter, ' '..='~') {
            escaped.push(letter);
        } else {
            let units = letter.encode_utf16(&mut [0; 2]).iter().map(|unit| format!("\\u{unit:04x}")).collect::<String>();
            escaped.push_str(&units);
        }
    }
    escaped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::windows::sim::{StaticBackend, endpoint};
    use crate::clock::RecordingLog;

    fn list(backend: Result<StaticBackend, String>) -> (String, Vec<String>) {
        let log = RecordingLog::new();
        let connect = || backend.map(|backend| Box::new(backend) as Box<dyn AudioBackend>);
        (listing_json(&list_devices(connect, &log)), log.lines())
    }

    #[test]
    fn names_are_printed_as_one_ascii_json_line_without_repeats() {
        let (json, log) = list(Ok(StaticBackend {
            microphones: Ok(vec![
                endpoint("1", "  Micrófono A  "),
                endpoint("2", "Micrófono A"),
                endpoint("3", "Micrófono \"B\" 😀"),
            ]),
            speakers: Ok(vec![endpoint("4", "Altavoz 1"), endpoint("5", "Altavoz 1 "), endpoint("6", "Altavoz 2")]),
            ..StaticBackend::default()
        }));
        assert_eq!(
            json,
            r#"{"microphones": ["Micr\u00f3fono A", "Micr\u00f3fono \"B\" \ud83d\ude00"], "speakers": ["Altavoz 1", "Altavoz 2"]}"#
        );
        assert!(log.is_empty());
    }

    #[test]
    fn a_listing_failure_empties_both_lists_and_explains_it() {
        let (json, log) = list(Ok(StaticBackend {
            microphones: Err("RDP sin dispositivos de audio".into()),
            speakers: Ok(vec![endpoint("4", "Altavoz 1")]),
            ..StaticBackend::default()
        }));
        assert_eq!(json, r#"{"microphones": [], "speakers": [], "error": "RDP sin dispositivos de audio"}"#);
        assert_eq!(log, ["⚠️ No se pudieron listar dispositivos de audio: RDP sin dispositivos de audio"]);
    }

    #[test]
    fn an_unavailable_audio_system_is_reported_the_same_way() {
        let (json, log) = list(Err("COM".into()));
        assert_eq!(json, r#"{"microphones": [], "speakers": [], "error": "COM"}"#);
        assert_eq!(log.len(), 1);
    }
}

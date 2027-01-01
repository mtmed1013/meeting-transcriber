//! Endpoint selection: the configured device, the system default and the microphone fallbacks.

use crate::capture::frame::Source;
use crate::clock::LogSink;
use std::collections::HashSet;

/// Name fragments of built-in microphones, which are tried before the other fallbacks.
pub const INTEGRATED_TERMS: [&str; 9] = [
    "array", "integrated", "internal", "built-in", "builtin", "realtek", "conexant",
    "intel smart sound", "microphone array",
];
/// Error when no endpoint matches the configured name.
pub const ERROR_NAME_NOT_FOUND: &str = "no hay ningún dispositivo con ese nombre";

/// One audio endpoint. Names can repeat (RDP calls every endpoint "Audio remoto"); ids cannot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    pub id: String,
    pub name: String,
}

/// Audio recorded from an endpoint: mono f32 at the worker rate.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RecordedBlock {
    pub samples: Vec<f32>,
    /// Gaps reported by the driver since the previous block.
    pub discontinuities: u32,
}

/// An open capture stream.
pub trait Recorder {
    /// Returns the next block, waiting for it when needed.
    fn record(&mut self) -> Result<RecordedBlock, String>;
}

/// Access to the audio endpoints. [`Source::Microphone`] means capture endpoints and
/// [`Source::System`] means render endpoints, which are recorded through loopback.
pub trait AudioBackend {
    /// Every active endpoint of the source.
    fn endpoints(&self, source: Source) -> Result<Vec<Endpoint>, String>;
    /// The system default endpoint of the source.
    fn default_endpoint(&self, source: Source) -> Result<Endpoint, String>;
    /// Opens the endpoint with exactly this id, with a device buffer of `buffer_seconds`.
    fn open(&self, source: Source, id: &str, buffer_seconds: f64) -> Result<Box<dyn Recorder + '_>, String>;
}

/// Device names chosen in the settings; empty means the system default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeviceNames {
    pub microphone: String,
    pub speaker: String,
}

impl DeviceNames {
    /// Configured name for `source`, empty when it follows the system default.
    pub fn for_source(&self, source: Source) -> &str {
        match source {
            Source::Microphone => &self.microphone,
            Source::System => &self.speaker,
        }
    }
}

/// Finds an endpoint by id, exact name, part of the name, or letters of the name in order
/// starting at its first one (the loose matching SoundCard offered). Pure.
pub fn match_endpoint<'a>(query: &str, endpoints: &'a [Endpoint]) -> Option<&'a Endpoint> {
    let find = |matches: &dyn Fn(&Endpoint) -> bool| endpoints.iter().find(|endpoint| matches(endpoint));
    find(&|endpoint| endpoint.id == query)
        .or_else(|| find(&|endpoint| endpoint.name == query))
        .or_else(|| find(&|endpoint| endpoint.name.contains(query)))
        .or_else(|| find(&|endpoint| has_scattered_letters(query, &endpoint.name)))
}

/// Whether `name` starts with the first letter of `query` and contains the rest in order.
fn has_scattered_letters(query: &str, name: &str) -> bool {
    let mut letters = name.chars();
    name.chars().next() == query.chars().next()
        && query.chars().all(|wanted| letters.any(|letter| letter == wanted))
}

/// The endpoint that the settings or the system currently prefer for `source`.
pub fn select_endpoint(backend: &dyn AudioBackend, source: Source, names: &DeviceNames) -> Result<Endpoint, String> {
    match names.for_source(source) {
        "" => backend.default_endpoint(source),
        name => find_by_name(name, &backend.endpoints(source)?),
    }
}

fn find_by_name(name: &str, endpoints: &[Endpoint]) -> Result<Endpoint, String> {
    match_endpoint(name, endpoints).cloned().ok_or_else(|| ERROR_NAME_NOT_FOUND.to_string())
}

/// Endpoints to try in order. System audio has a single choice; the microphone falls back from
/// the configured one to the default, then to built-in inputs, then to the rest.
pub fn candidates(
    backend: &dyn AudioBackend,
    source: Source,
    names: &DeviceNames,
    log: &dyn LogSink,
) -> Result<Vec<Endpoint>, String> {
    if source == Source::System {
        return select_endpoint(backend, source, names).map(|endpoint| vec![endpoint]);
    }
    let mut available = backend.endpoints(source)?;
    let mut ordered = Vec::new();
    if !names.microphone.is_empty() {
        match find_by_name(&names.microphone, &available) {
            Ok(endpoint) => ordered.push(endpoint),
            Err(error) => log.log(&format!(
                "⚠️ No se encontró WINDOWS_MICROPHONE='{}': {error}; buscando entradas disponibles",
                names.microphone
            )),
        }
    }
    match backend.default_endpoint(source) {
        Ok(endpoint) => ordered.push(endpoint),
        Err(error) => log.log(&format!("⚠️ No se pudo consultar el micrófono predeterminado: {error}")),
    }
    available.sort_by_cached_key(|endpoint| {
        let name = endpoint.name.to_lowercase();
        (!INTEGRATED_TERMS.iter().any(|term| name.contains(term)), name)
    });
    ordered.extend(available);
    let mut seen = HashSet::new();
    ordered.retain(|endpoint| seen.insert(endpoint.id.clone()));
    Ok(ordered)
}

/// Trimmed names in first-seen order, without blanks or repeats. Pure.
pub fn unique_names(endpoints: &[Endpoint]) -> Vec<String> {
    let mut seen = HashSet::new();
    endpoints
        .iter()
        .map(|endpoint| endpoint.name.trim())
        .filter(|name| !name.is_empty() && seen.insert(*name))
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::windows::sim::{StaticBackend, endpoint};
    use crate::clock::RecordingLog;

    fn ids(endpoints: &[Endpoint]) -> Vec<&str> {
        endpoints.iter().map(|endpoint| endpoint.id.as_str()).collect()
    }

    fn names(microphone: &str, speaker: &str) -> DeviceNames {
        DeviceNames { microphone: microphone.into(), speaker: speaker.into() }
    }

    #[test]
    fn loopback_uses_the_render_id_and_not_the_duplicate_name() {
        let backend = StaticBackend {
            microphones: Ok(vec![endpoint("capture-id", "Audio remoto")]),
            speakers: Ok(vec![endpoint("render-id", "Audio remoto")]),
            default_microphone: Ok(endpoint("capture-id", "Audio remoto")),
            default_speaker: Ok(endpoint("render-id", "Audio remoto")),
        };
        for speaker in ["", "Audio remoto"] {
            let selected = select_endpoint(&backend, Source::System, &names("", speaker)).unwrap();
            assert_eq!(selected.id, "render-id");
        }
    }

    #[test]
    fn endpoints_match_by_id_then_exact_then_partial_then_scattered_letters() {
        let endpoints = [
            endpoint("1", "Micrófono USB (2)"),
            endpoint("2", "Micrófono USB"),
            endpoint("Micrófono USB", "Otro"),
        ];
        let found = |query: &str| match_endpoint(query, &endpoints).map(|endpoint| endpoint.id.as_str());
        assert_eq!(found("Micrófono USB"), Some("Micrófono USB"));
        assert_eq!(match_endpoint("Micrófono USB", &endpoints[..2]).unwrap().id, "2");
        assert_eq!(found("USB (2"), Some("1"));
        assert_eq!(found("MUB"), Some("1"));
        assert_eq!(found("USB2"), None, "scattered letters start at the first one");
        assert_eq!(found("nada"), None);
    }

    #[test]
    fn microphones_are_tried_configured_then_default_then_built_in_then_by_name() {
        let backend = StaticBackend {
            microphones: Ok(vec![
                endpoint("z", "Zoom H1"),
                endpoint("r", "Realtek Audio"),
                endpoint("h", "Headset"),
                endpoint("c", "Cámara"),
                endpoint("a", "Microphone ARRAY"),
            ]),
            default_microphone: Ok(endpoint("h", "Headset")),
            ..StaticBackend::default()
        };
        let log = RecordingLog::new();
        let found = candidates(&backend, Source::Microphone, &names("Zoom", ""), &log).unwrap();
        assert_eq!(ids(&found), ["z", "h", "a", "r", "c"]);
        assert!(log.lines().is_empty());
    }

    #[test]
    fn an_unknown_microphone_name_and_a_missing_default_still_find_the_available_ones() {
        let backend = StaticBackend {
            microphones: Ok(vec![endpoint("m", "Mic")]),
            default_microphone: Err("sin predeterminado".into()),
            ..StaticBackend::default()
        };
        let log = RecordingLog::new();
        let found = candidates(&backend, Source::Microphone, &names("Perdido", ""), &log).unwrap();
        assert_eq!(ids(&found), ["m"]);
        assert_eq!(
            log.lines(),
            [
                "⚠️ No se encontró WINDOWS_MICROPHONE='Perdido': no hay ningún dispositivo con ese nombre; buscando entradas disponibles",
                "⚠️ No se pudo consultar el micrófono predeterminado: sin predeterminado",
            ]
        );
    }

    #[test]
    fn listing_failures_reach_the_caller() {
        let backend = StaticBackend { microphones: Err("RDP".into()), ..StaticBackend::default() };
        let log = RecordingLog::new();
        assert_eq!(candidates(&backend, Source::Microphone, &DeviceNames::default(), &log), Err("RDP".into()));
    }

    #[test]
    fn names_are_trimmed_and_deduplicated_in_order() {
        let endpoints = [
            endpoint("1", "  Micrófono A  "),
            endpoint("2", "Micrófono A"),
            endpoint("3", " "),
            endpoint("4", "Micrófono B"),
        ];
        assert_eq!(unique_names(&endpoints), ["Micrófono A", "Micrófono B"]);
    }
}

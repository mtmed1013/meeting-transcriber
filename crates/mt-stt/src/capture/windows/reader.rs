//! Recovery state machine of one source: finds an endpoint, records it and reopens it when the
//! device fails or the preferred endpoint changes (`reader` in `windows_audio.py`).

use super::devices::{AudioBackend, DeviceNames, Endpoint, Recorder, candidates, select_endpoint};
use crate::capture::buffer::samples_to_ns;
use crate::capture::frame::{CapturePacket, Source};
use crate::clock::{LogSink, MonoClock, seconds_to_ns};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc::Sender;

/// An endpoint that fails is skipped for this long, unless the device list changes.
pub const DEVICE_RETRY_PENALTY_SECONDS: f64 = 10.0;
/// Interval between checks of the preferred endpoint while recording.
pub const ENDPOINT_CHECK_SECONDS: f64 = 2.0;
/// Longest wait between searches.
pub const MAX_BACKOFF_SECONDS: u64 = 5;
/// Largest exponent of the search backoff.
pub const MAX_BACKOFF_EXPONENT: u32 = 4;
/// Lag beyond the device buffer after which the timeline realigns to the clock.
pub const REALIGN_MARGIN_SECONDS: f64 = 0.5;

/// Lag after which a reader with this device buffer realigns its timeline to the clock.
pub fn max_lag_ns(buffer_seconds: f64) -> i64 {
    seconds_to_ns(buffer_seconds + REALIGN_MARGIN_SECONDS)
}

/// Name of the source in the logs.
pub fn source_label(source: Source) -> &'static str {
    match source {
        Source::Microphone => "micrófono",
        Source::System => "loopback",
    }
}

/// What the capture needs to know about the user's settings.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureSettings {
    pub names: DeviceNames,
    /// Length of the device buffer, in seconds.
    pub buffer_seconds: f64,
}

/// Something that happened in a reader.
#[derive(Debug, Clone, PartialEq)]
pub enum ReaderEventKind {
    /// An endpoint was opened.
    Opened { device: String },
    /// A block was recorded.
    Block { packet: CapturePacket, discontinuities: u32 },
    /// The open endpoint failed.
    Failed,
    /// The reader could not start and will not deliver anything.
    Unavailable { reason: String },
}

/// Message from a reader to the supervisor.
#[derive(Debug, Clone, PartialEq)]
pub struct ReaderEvent {
    pub source: Source,
    /// Which reader of the source sent it; replaced readers are ignored.
    pub generation: u32,
    pub at_ns: i64,
    pub kind: ReaderEventKind,
}

/// Seconds to wait after `failures` consecutive failures: 2, 4, then 5. Pure.
pub fn backoff_seconds(failures: u32) -> u64 {
    retry_delay_seconds(failures, MAX_BACKOFF_SECONDS)
}

/// Exponential delay after `failures` consecutive failures, at most `max_seconds`. Pure.
pub fn retry_delay_seconds(failures: u32, max_seconds: u64) -> u64 {
    2_u64.pow(failures.min(MAX_BACKOFF_EXPONENT)).min(max_seconds)
}

/// Endpoints left to try in one search.
struct Attempt {
    /// Endpoints with their position in the candidate list.
    remaining: VecDeque<(usize, Endpoint)>,
    /// Whether any endpoint of this search recorded before failing.
    opened: bool,
}

struct Stream<'a> {
    recorder: Box<dyn Recorder + 'a>,
    endpoint: Endpoint,
    attempt: Attempt,
    /// Timeline position of the next sample.
    cursor_ns: i64,
    check_at_ns: i64,
    received_audio: bool,
}

enum State<'a> {
    Searching,
    Opening(Attempt),
    Recording(Stream<'a>),
}

/// Reader of one source. Each [`SourceReader::step`] does one action and says when to continue.
pub struct SourceReader<'a> {
    source: Source,
    generation: u32,
    backend: &'a dyn AudioBackend,
    settings: &'a CaptureSettings,
    log: &'a dyn LogSink,
    output: Sender<ReaderEvent>,
    state: State<'a>,
    failures: u32,
    /// Failed endpoints and when they can be tried again.
    penalties: HashMap<String, i64>,
    listed: HashSet<String>,
    preferred: Option<String>,
}

impl<'a> SourceReader<'a> {
    /// Creates a reader that starts by searching for an endpoint.
    pub fn new(
        source: Source,
        generation: u32,
        backend: &'a dyn AudioBackend,
        settings: &'a CaptureSettings,
        log: &'a dyn LogSink,
        output: Sender<ReaderEvent>,
    ) -> Self {
        Self {
            source,
            generation,
            backend,
            settings,
            log,
            output,
            state: State::Searching,
            failures: 0,
            penalties: HashMap::new(),
            listed: HashSet::new(),
            preferred: None,
        }
    }

    /// Performs the next action and returns the time at which the following one is due.
    pub fn step(&mut self, clock: &dyn MonoClock) -> i64 {
        match std::mem::replace(&mut self.state, State::Searching) {
            State::Searching => self.search(clock),
            State::Opening(attempt) => self.open_next(attempt, clock),
            State::Recording(stream) => self.record(stream, clock),
        }
    }

    /// Lists the endpoints to try, forgetting penalties when the devices changed.
    fn search(&mut self, clock: &dyn MonoClock) -> i64 {
        self.follow_preferred();
        let candidates = match candidates(self.backend, self.source, &self.settings.names, self.log) {
            Ok(candidates) => candidates,
            Err(error) => {
                let delay = self.next_backoff();
                self.log.log(&format!(
                    "⚠️ No se pudieron consultar dispositivos de {}: {error}; reintento en {delay}s",
                    self.label()
                ));
                return clock.now_ns() + seconds_to_ns(delay as f64);
            }
        };
        let listed: HashSet<String> = candidates.iter().map(|endpoint| endpoint.id.clone()).collect();
        if listed != self.listed {
            if !self.penalties.is_empty() {
                self.log.log(&format!(
                    "🔄 Cambió la lista de dispositivos de {}; se reintentan todos",
                    self.label()
                ));
                self.penalties.clear();
            }
            self.listed = listed;
        }
        self.state =
            State::Opening(Attempt { remaining: candidates.into_iter().enumerate().collect(), opened: false });
        clock.now_ns()
    }

    /// Opens the next endpoint without a penalty, or schedules another search.
    fn open_next(&mut self, mut attempt: Attempt, clock: &dyn MonoClock) -> i64 {
        let now_ns = clock.now_ns();
        let next = std::iter::from_fn(|| attempt.remaining.pop_front())
            .find(|(_, endpoint)| self.penalties.get(&endpoint.id).is_none_or(|until_ns| *until_ns <= now_ns));
        let Some((index, endpoint)) = next else {
            if attempt.opened {
                return now_ns;
            }
            let delay = self.next_backoff();
            self.log.log(&format!("⚠️ No se pudo abrir {}; nueva búsqueda en {delay}s", self.label()));
            return now_ns + seconds_to_ns(delay as f64);
        };
        self.log.log(&format!("🎙️ Probando {}: {} (id={})", self.label(), endpoint.name, endpoint.id));
        let recorder = match self.backend.open(self.source, &endpoint.id, self.settings.buffer_seconds) {
            Ok(recorder) => recorder,
            Err(error) => return self.fail(endpoint, attempt, &error, clock),
        };
        if self.source == Source::Microphone {
            self.log.log(&match index {
                0 => format!("✅ Micrófono seleccionado: {}", endpoint.name),
                _ => format!("🔁 Micrófono predeterminado no disponible; usando respaldo: {}", endpoint.name),
            });
        }
        let now_ns = clock.now_ns();
        self.send(now_ns, ReaderEventKind::Opened { device: endpoint.name.clone() });
        attempt.opened = true;
        self.state = State::Recording(Stream {
            recorder,
            endpoint,
            attempt,
            cursor_ns: now_ns,
            check_at_ns: now_ns + seconds_to_ns(ENDPOINT_CHECK_SECONDS),
            received_audio: false,
        });
        now_ns
    }

    /// Records one block and, every few seconds, checks that the endpoint is still the preferred one.
    fn record(&mut self, mut stream: Stream<'a>, clock: &dyn MonoClock) -> i64 {
        let block = match stream.recorder.record() {
            Ok(block) => block,
            Err(error) => {
                let Stream { recorder, endpoint, attempt, .. } = stream;
                drop(recorder);
                return self.fail(endpoint, attempt, &error, clock);
            }
        };
        let now_ns = clock.now_ns();
        let mut due_ns = now_ns;
        if !block.samples.is_empty() {
            let duration_ns = samples_to_ns(block.samples.len());
            if now_ns - stream.cursor_ns > max_lag_ns(self.settings.buffer_seconds) {
                stream.cursor_ns = now_ns - duration_ns;
            }
            let samples = block.samples.iter().map(|sample| if sample.is_finite() { *sample } else { 0.0 });
            let packet =
                CapturePacket { source: self.source, start_ns: stream.cursor_ns, samples: samples.collect() };
            self.send(now_ns, ReaderEventKind::Block { packet, discontinuities: block.discontinuities });
            stream.cursor_ns += duration_ns;
            due_ns = now_ns.max(stream.cursor_ns);
            if !stream.received_audio {
                stream.received_audio = true;
                self.log.log(&format!("✅ Recibiendo audio de {} (puede ser silencio)", self.label()));
            }
            self.failures = 0;
        }
        if now_ns >= stream.check_at_ns {
            stream.check_at_ns = now_ns + seconds_to_ns(ENDPOINT_CHECK_SECONDS);
            if self.follow_preferred() {
                return due_ns;
            }
        }
        self.state = State::Recording(stream);
        due_ns
    }

    /// Penalises a failed endpoint. A microphone tries the next one at once; the loopback, which
    /// has no alternative, waits.
    fn fail(&mut self, endpoint: Endpoint, attempt: Attempt, error: &str, clock: &dyn MonoClock) -> i64 {
        let now_ns = clock.now_ns();
        self.log.log(&format!("⚠️ No se pudo abrir {} '{}': {error}", self.label(), endpoint.name));
        self.penalties.insert(endpoint.id, now_ns + seconds_to_ns(DEVICE_RETRY_PENALTY_SECONDS));
        self.send(now_ns, ReaderEventKind::Failed);
        if self.source == Source::Microphone {
            self.state = State::Opening(attempt);
            return now_ns;
        }
        now_ns + seconds_to_ns(self.next_backoff() as f64)
    }

    /// Updates the preferred endpoint; true when it changed. Unreadable endpoints change nothing.
    fn follow_preferred(&mut self) -> bool {
        let Ok(endpoint) = select_endpoint(self.backend, self.source, &self.settings.names) else {
            return false;
        };
        let changed = self.preferred.as_ref().is_some_and(|preferred| *preferred != endpoint.id);
        if changed {
            self.log.log(&format!(
                "🔄 Cambió el dispositivo de {} (nuevo id={}); se reabre",
                self.label(),
                endpoint.id
            ));
            self.penalties.clear();
        }
        self.preferred = Some(endpoint.id);
        changed
    }

    fn next_backoff(&mut self) -> u64 {
        self.failures += 1;
        backoff_seconds(self.failures)
    }

    fn label(&self) -> &'static str {
        source_label(self.source)
    }

    fn send(&self, at_ns: i64, kind: ReaderEventKind) {
        // The supervisor hangs up only while closing, when the event no longer matters.
        let _ = self.output.send(ReaderEvent { source: self.source, generation: self.generation, at_ns, kind });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::windows::sim::{Play, SimBackend, endpoint, settings};
    use crate::clock::RecordingLog;
    use std::sync::mpsc;

    /// Steps a reader until the simulated time passes `seconds`.
    fn run(backend: &SimBackend, source: Source, seconds: f64) -> (Vec<ReaderEvent>, Vec<String>) {
        let settings = settings();
        let log = RecordingLog::new();
        let (sender, receiver) = mpsc::channel();
        let mut reader = SourceReader::new(source, 0, backend, &settings, &log, sender);
        for _ in 0..10_000 {
            let due_ns = reader.step(&backend.clock);
            if backend.clock.advance_to(due_ns) > seconds {
                return (receiver.try_iter().collect(), log.lines());
            }
        }
        panic!("the reader never let time pass");
    }

    fn block_starts(events: &[ReaderEvent]) -> Vec<i64> {
        events
            .iter()
            .filter_map(|event| match &event.kind {
                ReaderEventKind::Block { packet, .. } => Some(packet.start_ns),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn backoff_grows_to_five_seconds() {
        assert_eq!([1, 2, 3, 4, 5, 90].map(backoff_seconds), [2, 4, 5, 5, 5, 5]);
    }

    #[test]
    fn instant_blocks_are_paced_on_a_continuous_timeline() {
        let backend = SimBackend::default();
        let (events, log) = run(&backend, Source::System, 1.0);
        let starts = block_starts(&events);
        assert_eq!(starts.len(), 21);
        assert!(starts.windows(2).all(|pair| pair[1] - pair[0] == 50_000_000));
        assert_eq!(events[0].kind, ReaderEventKind::Opened { device: "Audio remoto".into() });
        assert_eq!(
            log,
            ["🎙️ Probando loopback: Audio remoto (id=speaker)", "✅ Recibiendo audio de loopback (puede ser silencio)"]
        );
    }

    #[test]
    fn non_finite_samples_become_silence() {
        let backend = SimBackend { play: |_, _| Play::Tone(f32::NAN), ..SimBackend::default() };
        let (events, _) = run(&backend, Source::System, 0.1);
        let ReaderEventKind::Block { packet, .. } = &events[1].kind else { panic!("expected a block") };
        assert!(packet.samples.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn a_late_recorder_realigns_the_timeline_to_the_clock() {
        // The driver holds one block for 3 s, more than the buffer can contain.
        let backend = SimBackend {
            play: |seconds, _| if seconds < 1.0 { Play::Tone(0.5) } else { Play::Late(0.5, 3.0) },
            ..SimBackend::default()
        };
        let (events, _) = run(&backend, Source::System, 2.0);
        let starts = block_starts(&events);
        assert_eq!(starts.last(), Some(&3_950_000_000), "50 ms before the block was received at 4 s");
    }

    #[test]
    fn the_preferred_endpoint_is_checked_every_two_seconds_and_followed() {
        let backend = SimBackend {
            default: |source, seconds| match source {
                Source::System => Ok(endpoint("speaker", "Audio remoto")),
                Source::Microphone if seconds < 2.5 => Ok(endpoint("A", "Mic A")),
                Source::Microphone => Ok(endpoint("B", "Mic B")),
            },
            endpoints: |_, _| vec![endpoint("A", "Mic A"), endpoint("B", "Mic B")],
            ..SimBackend::default()
        };
        let (_, log) = run(&backend, Source::Microphone, 7.0);
        assert_eq!(backend.opened(), [(0.0, "A".to_string()), (4.05, "B".to_string())]);
        assert!(log.contains(&"🔄 Cambió el dispositivo de micrófono (nuevo id=B); se reabre".to_string()));
    }

    #[test]
    fn a_working_fallback_microphone_is_kept() {
        let backend = SimBackend {
            endpoints: |_, _| vec![endpoint("A", "Mic A"), endpoint("B", "Mic B")],
            default: |_, _| Ok(endpoint("A", "Mic A")),
            play: |_, id| if id == "A" { Play::Fails } else { Play::Tone(0.5) },
            ..SimBackend::default()
        };
        let (_, log) = run(&backend, Source::Microphone, 30.0);
        assert_eq!(backend.opened(), [(0.0, "B".to_string())]);
        assert!(log.contains(&"⚠️ No se pudo abrir micrófono 'Mic A': AUDCLNT_E_DEVICE_INVALIDATED".to_string()));
        assert!(log.contains(&"🔁 Micrófono predeterminado no disponible; usando respaldo: Mic B".to_string()));
    }

    #[test]
    fn a_microphone_that_fails_while_recording_falls_back_without_waiting() {
        let backend = SimBackend {
            endpoints: |_, _| vec![endpoint("A", "Mic A"), endpoint("B", "Mic B")],
            default: |_, _| Ok(endpoint("A", "Mic A")),
            play: |seconds, id| if id == "A" && seconds >= 1.0 { Play::Fails } else { Play::Tone(0.5) },
            ..SimBackend::default()
        };
        let (events, _) = run(&backend, Source::Microphone, 3.0);
        assert_eq!(backend.opened(), [(0.0, "A".to_string()), (1.0, "B".to_string())]);
        assert!(events.iter().any(|event| event.kind == ReaderEventKind::Failed));
    }

    #[test]
    fn a_broken_endpoint_waits_for_its_penalty() {
        let backend = SimBackend {
            play: |seconds, _| if seconds < 5.0 { Play::Fails } else { Play::Tone(0.5) },
            ..SimBackend::default()
        };
        let (_, log) = run(&backend, Source::System, 15.0);
        // Fails at 0 s; the searches at 2 s and 6 s skip it and the one at 11 s is past the penalty.
        assert_eq!(backend.opened(), [(11.0, "speaker".to_string())]);
        assert!(log.contains(&"⚠️ No se pudo abrir loopback; nueva búsqueda en 4s".to_string()));
    }

    #[test]
    fn a_changed_device_list_clears_every_penalty() {
        let backend = SimBackend {
            endpoints: |_, seconds| {
                let mut list = vec![endpoint("A", "Mic A")];
                if seconds >= 1.0 {
                    list.push(endpoint("B", "Mic B"));
                }
                list
            },
            default: |_, _| Ok(endpoint("A", "Mic A")),
            play: |seconds, _| if seconds < 1.0 { Play::Fails } else { Play::Tone(0.5) },
            ..SimBackend::default()
        };
        let (_, log) = run(&backend, Source::Microphone, 3.0);
        assert_eq!(backend.opened(), [(2.0, "A".to_string())]);
        assert!(log.contains(&"🔄 Cambió la lista de dispositivos de micrófono; se reintentan todos".to_string()));
    }

    #[test]
    fn a_query_failure_is_retried_with_backoff() {
        let backend = SimBackend {
            default: |_, seconds| {
                if seconds < 1.0 { Err("RDP reconnecting".into()) } else { Ok(endpoint("speaker", "Audio remoto")) }
            },
            ..SimBackend::default()
        };
        let (_, log) = run(&backend, Source::System, 3.0);
        assert_eq!(backend.opened(), [(2.0, "speaker".to_string())]);
        assert_eq!(
            log[0],
            "⚠️ No se pudieron consultar dispositivos de loopback: RDP reconnecting; reintento en 2s"
        );
    }
}

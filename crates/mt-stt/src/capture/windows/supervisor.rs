//! Coordinates both readers: mixes their blocks, replaces a hung reader, reports levels and ends
//! the capture only when no source ever delivered audio (`capture` in `windows_audio.py`).

use super::mixer::{MixedWindow, WindowMixer};
use super::queue::WindowSender;
use super::reader::{ReaderEvent, ReaderEventKind, source_label};
use crate::capture::frame::Source;
use crate::capture::levels::AudioLevelStats;
use crate::capture::mixer::DIAGNOSTIC_SECONDS;
use crate::clock::{LogSink, MonoClock, seconds_to_ns};
use crate::session::samples_seconds;
use std::sync::mpsc::Receiver;
use std::time::Duration;

/// A source that stops delivering blocks for this long is reopened by a new reader.
pub const SOURCE_STALL_SECONDS: f64 = 10.0;
/// Time without any audio at the start after which the capture is unusable.
pub const STARTUP_GRACE_SECONDS: f64 = 20.0;
/// Age of the last block after which the report says a source has no samples.
pub const NO_SAMPLES_SECONDS: f64 = 3.0;
/// RMS below which the report calls a source silent.
pub const SILENCE_RMS: f64 = 0.001;
/// Interval of the supervisor loop.
pub const TICK: Duration = Duration::from_millis(20);
/// Both sources, in report order.
pub const SOURCES: [Source; 2] = [Source::Microphone, Source::System];

/// Why a capture ended by itself.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CaptureError {
    /// No source delivered audio, so there is nothing to transcribe.
    #[error("{0}")]
    NoAudioSources(&'static str),
    /// Any other failure; the capture can be started again.
    #[error("{0}")]
    Interrupted(String),
}

/// Fatal error when every reader ended.
pub const ERROR_NO_READERS: CaptureError = CaptureError::NoAudioSources(
    "Ninguna fuente WASAPI pudo iniciar; revisa los errores de captura",
);
/// Fatal error when the startup grace passes without audio.
pub const ERROR_NO_AUDIO: CaptureError = CaptureError::NoAudioSources(
    "Ninguna fuente WASAPI entregó audio; revisa los dispositivos y los permisos de micrófono",
);

/// Log once both readers were started.
pub const LOG_CAPTURE_STARTED: &str =
    "🛡️ WASAPI: fuentes independientes, modo compartido, bloques de 50 ms";

/// Runs the readers: real threads in the worker, a simulation in the tests.
pub trait Readers {
    /// Starts a reader, replacing the current one of the same source.
    fn start(&mut self, source: Source, generation: u32) -> Result<(), CaptureError>;
    /// Whether any reader is still running.
    fn any_running(&self) -> bool;
    /// Lets `duration` pass while the readers work.
    fn wait(&mut self, duration: Duration);
    /// Stops every reader, returning the sources whose reader is stuck in the driver.
    fn close(&mut self) -> Vec<Source>;
}

/// Collaborators of [`run_capture`].
pub struct CaptureContext<'a> {
    pub clock: &'a dyn MonoClock,
    pub log: &'a dyn LogSink,
    /// Whether the session asked to stop.
    pub stopped: &'a dyn Fn() -> bool,
    pub output: &'a WindowSender,
    pub buffer_seconds: f64,
}

/// What is known about one source.
#[derive(Debug)]
struct SourceStatus {
    source: Source,
    generation: u32,
    device: String,
    active: bool,
    last_ns: i64,
    samples: usize,
    level: f64,
    peak: f32,
    discontinuities: u32,
}

impl SourceStatus {
    fn new(source: Source, now_ns: i64) -> Self {
        Self {
            source,
            generation: 0,
            device: String::new(),
            active: false,
            last_ns: now_ns,
            samples: 0,
            level: 0.0,
            peak: 0.0,
            discontinuities: 0,
        }
    }

    fn opened(&mut self, device: String, at_ns: i64) {
        self.device = device;
        self.active = true;
        // Otherwise a source that was away for long would look stalled before its first block.
        self.last_ns = at_ns;
    }

    fn received(&mut self, samples: &[f32], discontinuities: u32, at_ns: i64) {
        let mut stats = AudioLevelStats::default();
        stats.accumulate(samples);
        self.active = true;
        self.last_ns = at_ns;
        self.samples += samples.len();
        self.level = stats.rms();
        self.peak = self.peak.max(stats.peak);
        self.discontinuities += discontinuities;
    }

    /// A driver call that never returns cannot be interrupted, only replaced.
    fn is_stalled(&self, now_ns: i64) -> bool {
        self.active && self.samples > 0 && now_ns - self.last_ns > seconds_to_ns(SOURCE_STALL_SECONDS)
    }

    fn is_late(&self, now_ns: i64) -> bool {
        now_ns - self.last_ns > seconds_to_ns(NO_SAMPLES_SECONDS)
    }

    fn report_line(&self, now_ns: i64, missing_frames: usize) -> String {
        let status = if self.is_late(now_ns) {
            "sin muestras"
        } else if self.level < SILENCE_RMS {
            "silencio/nivel bajo"
        } else {
            "audio presente"
        };
        let device = if self.device.is_empty() { "sin dispositivo" } else { &self.device };
        format!(
            "📊 {} ({device}): {status}; discontinuidades={}; RMS={:.6}; pico={:.6}; recibido={:.1}s; huecos={:.1}s/{DIAGNOSTIC_SECONDS}s",
            source_label(self.source),
            self.discontinuities,
            self.level,
            self.peak,
            samples_seconds(self.samples),
            samples_seconds(missing_frames),
        )
    }
}

/// Mixer and source states fed by the reader events.
struct Supervisor<'a> {
    context: &'a CaptureContext<'a>,
    events: &'a Receiver<ReaderEvent>,
    errors: &'a mut Vec<String>,
    mixer: WindowMixer,
    statuses: [SourceStatus; 2],
    started_ns: i64,
    next_report_ns: i64,
}

/// Captures until `stopped`. Readers that could not start are reported in `errors`.
pub fn run_capture(
    readers: &mut dyn Readers,
    events: &Receiver<ReaderEvent>,
    context: &CaptureContext<'_>,
    errors: &mut Vec<String>,
) -> Result<(), CaptureError> {
    let now_ns = context.clock.now_ns();
    let mut supervisor = Supervisor {
        context,
        events,
        errors,
        mixer: WindowMixer::new(now_ns, context.buffer_seconds),
        statuses: SOURCES.map(|source| SourceStatus::new(source, now_ns)),
        started_ns: now_ns,
        next_report_ns: now_ns + seconds_to_ns(DIAGNOSTIC_SECONDS as f64),
    };
    let result = supervisor.run(readers);
    let stuck = readers.close();
    supervisor.finish(&stuck);
    result
}

impl Supervisor<'_> {
    fn run(&mut self, readers: &mut dyn Readers) -> Result<(), CaptureError> {
        for status in &self.statuses {
            readers.start(status.source, status.generation)?;
        }
        self.context.log.log(LOG_CAPTURE_STARTED);
        while !(self.context.stopped)() {
            self.tick(readers)?;
            readers.wait(TICK);
        }
        Ok(())
    }

    fn tick(&mut self, readers: &mut dyn Readers) -> Result<(), CaptureError> {
        if !readers.any_running() {
            return Err(ERROR_NO_READERS);
        }
        self.receive_events();
        let now_ns = self.context.clock.now_ns();
        let windows = self.mixer.mix_ready(now_ns);
        self.send(windows);
        for status in self.statuses.iter_mut().filter(|status| status.is_stalled(now_ns)) {
            status.generation += 1;
            status.active = false;
            status.last_ns = now_ns;
            self.context.log.log(&format!(
                "🔁 {} dejó de entregar audio; se reabre la captura",
                source_label(status.source)
            ));
            readers.start(status.source, status.generation)?;
        }
        let any_audio = self.statuses.iter().any(|status| status.samples > 0);
        if !any_audio && now_ns - self.started_ns > seconds_to_ns(STARTUP_GRACE_SECONDS) {
            return Err(ERROR_NO_AUDIO);
        }
        if now_ns >= self.next_report_ns {
            self.report(now_ns);
        }
        Ok(())
    }

    fn receive_events(&mut self) {
        for event in self.events.try_iter() {
            let Some(status) = self
                .statuses
                .iter_mut()
                .find(|status| status.source == event.source && status.generation == event.generation)
            else {
                continue;
            };
            match event.kind {
                ReaderEventKind::Opened { device } => status.opened(device, event.at_ns),
                ReaderEventKind::Block { packet, discontinuities } => {
                    status.received(&packet.samples, discontinuities, event.at_ns);
                    self.mixer.push(&packet);
                }
                ReaderEventKind::Failed => status.active = false,
                ReaderEventKind::Unavailable { reason } => {
                    status.active = false;
                    self.errors.push(format!("Captura {}: {reason}", source_label(event.source)));
                }
            }
        }
    }

    fn send(&self, windows: Vec<MixedWindow>) {
        for window in windows {
            self.context.output.send(window);
        }
    }

    fn report(&mut self, now_ns: i64) {
        let missing = self.mixer.take_coverage();
        for status in &mut self.statuses {
            let missing_frames = match status.source {
                Source::Microphone => missing.missing_microphone_frames,
                Source::System => missing.missing_system_frames,
            };
            self.context.log.log(&status.report_line(now_ns, missing_frames));
            if status.is_late(now_ns) && status.active {
                self.context.log.log(&format!(
                    "⚠️ {} sin entregar datos; comprueba la conexión RDP",
                    source_label(status.source)
                ));
            }
            status.discontinuities = 0;
            status.peak = 0.0;
        }
        self.next_report_ns = now_ns + seconds_to_ns(DIAGNOSTIC_SECONDS as f64);
    }

    /// Queues the audio that remains after closing the readers, padding the last window.
    fn finish(&mut self, stuck: &[Source]) {
        self.receive_events();
        let windows = self.mixer.mix_remaining(self.context.clock.now_ns());
        self.send(windows);
        for source in stuck {
            self.context.log.log(&format!(
                "⚠️ {} sigue bloqueado en el controlador; guardando audio disponible",
                source_label(*source)
            ));
        }
        self.context.log.log(&format!(
            "📊 Captura cerrada: audio pendiente en cola={:.1}s",
            self.context.output.queued_seconds()
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::windows::queue::window_queue;
    use crate::capture::windows::sim::{Play, SimBackend, SimReaders, endpoint, settings};
    use crate::clock::RecordingLog;

    struct Outcome {
        result: Result<(), CaptureError>,
        windows: Vec<MixedWindow>,
        errors: Vec<String>,
        log: Vec<String>,
    }

    impl Outcome {
        fn peak_between(&self, from: f64, to: f64) -> f32 {
            self.windows
                .iter()
                .filter(|window| (seconds_to_ns(from)..seconds_to_ns(to)).contains(&window.start_ns))
                .flat_map(|window| &window.samples)
                .fold(0.0, |peak, sample| peak.max(*sample))
        }

        fn logged(&self, text: &str) -> bool {
            self.log.iter().any(|line| line.contains(text))
        }
    }

    /// Captures until the simulated time reaches `stop_at` seconds.
    fn capture(backend: &SimBackend, stop_at: f64) -> Outcome {
        let settings = settings();
        let log = RecordingLog::new();
        let (output, input) = window_queue();
        let (mut readers, events) = SimReaders::new(backend, &settings, &log);
        let stopped = || backend.clock.seconds() >= stop_at;
        let context = CaptureContext {
            clock: &backend.clock,
            log: &log,
            stopped: &stopped,
            output: &output,
            buffer_seconds: settings.buffer_seconds,
        };
        let mut errors = Vec::new();
        let result = run_capture(&mut readers, &events, &context, &mut errors);
        drop(output);
        let windows = std::iter::from_fn(|| input.receive(Duration::ZERO).ok().flatten()).collect();
        Outcome { result, windows, errors, log: log.lines() }
    }

    fn no_microphone(source: Source, _seconds: f64) -> Result<super::super::devices::Endpoint, String> {
        match source {
            Source::Microphone => Err("RDP microphone disconnected".into()),
            Source::System => Ok(endpoint("speaker", "Audio remoto")),
        }
    }

    #[test]
    fn a_missing_microphone_does_not_block_the_loopback() {
        let backend =
            SimBackend { default: no_microphone, endpoints: |_, _| Vec::new(), ..SimBackend::default() };
        let outcome = capture(&backend, 3.0);
        assert_eq!(outcome.result, Ok(()));
        assert!(outcome.errors.is_empty());
        // One source at full scale averages to 0.5 against the silent one.
        assert_eq!(outcome.peak_between(0.0, 3.0), 0.5);
        let samples: usize = outcome.windows.iter().map(|window| window.samples.len()).sum();
        assert!((46_400..=49_600).contains(&samples), "about 3 s, got {samples} samples");
    }

    #[test]
    fn a_missing_microphone_never_ends_the_session_after_the_startup_grace() {
        let backend =
            SimBackend { default: no_microphone, endpoints: |_, _| Vec::new(), ..SimBackend::default() };
        let outcome = capture(&backend, STARTUP_GRACE_SECONDS * 2.0);
        assert_eq!(outcome.result, Ok(()));
        assert_eq!(outcome.peak_between(39.0, 40.0), 0.5);
    }

    #[test]
    fn a_source_recovers_after_a_transient_error() {
        let backend = SimBackend {
            endpoints: |_, seconds| if seconds < 1.0 { Vec::new() } else { vec![endpoint("mic", "Mic")] },
            default: |source, seconds| match source {
                Source::Microphone if seconds < 1.0 => Err("RDP reconnecting".into()),
                Source::Microphone => Ok(endpoint("mic", "Mic")),
                Source::System => Err("sin altavoz".into()),
            },
            ..SimBackend::default()
        };
        let outcome = capture(&backend, 4.0);
        assert_eq!(outcome.result, Ok(()));
        assert_eq!(outcome.peak_between(2.5, 4.0), 0.5);
    }

    #[test]
    fn swapping_the_default_microphone_reopens_it_and_keeps_the_system_audio() {
        let backend = SimBackend {
            endpoints: |_, _| vec![endpoint("A", "Mic A"), endpoint("B", "Mic B")],
            default: |source, seconds| match source {
                Source::System => Ok(endpoint("speaker", "Audio remoto")),
                Source::Microphone if seconds < 1.5 => Ok(endpoint("A", "Mic A")),
                Source::Microphone => Ok(endpoint("B", "Mic B")),
            },
            ..SimBackend::default()
        };
        let outcome = capture(&backend, 5.0);
        assert_eq!(outcome.result, Ok(()));
        let opened: Vec<_> = backend.opened().into_iter().map(|(_, id)| id).collect();
        assert_eq!(opened, ["A", "speaker", "B"]);
        assert!(outcome.windows.windows(2).all(|pair| pair[1].start_ns - pair[0].start_ns == 50_000_000));
        assert_eq!(outcome.peak_between(3.0, 5.0), 1.0);
    }

    #[test]
    fn a_returning_microphone_is_retried_before_its_penalty_expires() {
        let backend = SimBackend {
            endpoints: |_, seconds| {
                if (1.0..5.0).contains(&seconds) { Vec::new() } else { vec![endpoint("M1", "Mic M1")] }
            },
            default: no_microphone,
            play: |seconds, id| if id == "M1" && seconds < 1.0 { Play::Fails } else { Play::Tone(0.8) },
            ..SimBackend::default()
        };
        let outcome = capture(&backend, 9.0);
        assert_eq!(outcome.result, Ok(()));
        // It failed at 0 s, so its penalty lasts until 10 s; the search at 6 s finds it again.
        assert!(backend.opened().contains(&(6.0, "M1".to_string())));
    }

    #[test]
    fn no_audio_from_any_source_is_fatal_after_the_grace() {
        let backend = SimBackend {
            endpoints: |_, _| vec![endpoint("mic", "Mic")],
            play: |_, _| Play::Fails,
            ..SimBackend::default()
        };
        let outcome = capture(&backend, 60.0);
        assert_eq!(outcome.result, Err(ERROR_NO_AUDIO));
        assert!(outcome.windows.is_empty());
        let seconds = backend.clock.seconds();
        assert!((20.0..20.1).contains(&seconds), "ended at {seconds}");
    }

    #[test]
    fn readers_that_cannot_start_end_the_capture_with_their_reasons() {
        let backend = SimBackend { unavailable: Some("COM 0x80010106"), ..SimBackend::default() };
        let outcome = capture(&backend, 60.0);
        assert_eq!(outcome.result, Err(ERROR_NO_READERS));
        assert_eq!(outcome.errors, ["Captura micrófono: COM 0x80010106", "Captura loopback: COM 0x80010106"]);
    }

    #[test]
    fn a_hung_source_is_replaced_after_ten_seconds() {
        let backend = SimBackend {
            endpoints: |_, _| vec![endpoint("mic", "Mic")],
            play: |seconds, id| {
                if id == "speaker" && (2.0..3.0).contains(&seconds) { Play::Hangs } else { Play::Tone(1.0) }
            },
            ..SimBackend::default()
        };
        let outcome = capture(&backend, 16.0);
        assert_eq!(outcome.result, Ok(()));
        assert!(outcome.logged("🔁 loopback dejó de entregar audio; se reabre la captura"));
        let speaker: Vec<f64> =
            backend.opened().into_iter().filter(|(_, id)| id == "speaker").map(|(at, _)| at).collect();
        assert_eq!(speaker.len(), 2, "replaced exactly once");
        assert!((11.9..12.1).contains(&speaker[1]), "replaced at {}", speaker[1]);
        assert_eq!(outcome.peak_between(5.0, 11.0), 0.5, "the microphone kept recording");
        assert_eq!(outcome.peak_between(13.0, 16.0), 1.0);
    }

    #[test]
    fn a_source_reopened_after_a_long_absence_is_not_taken_for_a_hung_one() {
        let mut status = SourceStatus::new(Source::System, 0);
        status.received(&[0.5], 0, 0);
        status.active = false;
        let reopened_ns = seconds_to_ns(60.0);
        status.opened("Audio remoto".into(), reopened_ns);
        assert!(!status.is_stalled(reopened_ns + seconds_to_ns(SOURCE_STALL_SECONDS)));
        assert!(status.is_stalled(reopened_ns + seconds_to_ns(SOURCE_STALL_SECONDS) + 1));
    }

    #[test]
    fn a_reader_stuck_at_shutdown_is_reported_and_the_audio_is_kept() {
        let backend = SimBackend {
            endpoints: |_, _| vec![endpoint("mic", "Mic")],
            play: |seconds, id| if id == "mic" && seconds >= 2.0 { Play::Hangs } else { Play::Tone(1.0) },
            ..SimBackend::default()
        };
        let outcome = capture(&backend, 4.0);
        assert!(outcome.logged("⚠️ micrófono sigue bloqueado en el controlador; guardando audio disponible"));
        assert!(outcome.windows.last().unwrap().start_ns >= seconds_to_ns(3.9), "the tail is flushed");
        assert!(outcome.logged("📊 Captura cerrada: audio pendiente en cola="));
    }

    #[test]
    fn levels_are_reported_every_fifteen_seconds() {
        let backend =
            SimBackend { default: no_microphone, endpoints: |_, _| Vec::new(), ..SimBackend::default() };
        let outcome = capture(&backend, 16.0);
        let report: Vec<_> = outcome.log.iter().filter(|line| line.starts_with("📊") && line.contains("RMS")).collect();
        assert_eq!(report.len(), 2);
        assert!(report[0].starts_with("📊 micrófono (sin dispositivo): sin muestras; discontinuidades=0; RMS=0.000000; pico=0.000000; recibido=0.0s; huecos="));
        assert!(report[1].starts_with("📊 loopback (Audio remoto): audio presente; discontinuidades=0; RMS=1.000000; pico=1.000000; recibido=15.1s; huecos=0.0s/15s"), "{}", report[1]);
    }
}

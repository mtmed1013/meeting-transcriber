//! `mt-stt-worker`: worker entry point. Runs the engine chosen by `TRANSCRIPTION_ENGINE` (Qwen3-ASR,
//! TinyASR or Whisper, with the `auto` fallback chain) over `--wav` files (smoke mode)
//! or, without `--wav`, over the live capture of macOS (ScreenCaptureKit helper) or Windows (WASAPI).

use chrono::Local;
use mt_stt::capture::helper;
use mt_stt::capture::live::{LOG_FINALIZED, LOG_SAVING_TO_PREFIX, LiveSession};
use mt_stt::capture::macos::{self, LiveError, LiveRun};
use mt_stt::capture::mixer::MixGains;
use mt_stt::capture::windows::check::run_check;
use mt_stt::capture::windows::devices::DeviceNames;
use mt_stt::capture::windows::listing::{list_devices, listing_json};
use mt_stt::capture::windows::queue::window_queue;
use mt_stt::capture::windows::reader::CaptureSettings;
use mt_stt::capture::windows::threads::{SharedLog, capture, sleep_unless_stopped};
use mt_stt::capture::windows::{connect, session as windows_session};
use mt_stt::cli::{self, Cli, DeviceMode, USAGE};
use mt_stt::clock::{LogSink, SystemClock, SystemMono};
use mt_stt::config::{WorkerConfig, home_dir};
use mt_stt::engine::{
    EnginePlatform, EngineRequest, ModelLoader, create_transcriber, engine_label, resolve_engine, whisper_size,
};
use mt_stt::env::EnvLookup;
use mt_stt::note;
use mt_stt::protocol::{EventSink, GuiEvent, JsonLineSink, NullSink};
use mt_stt::session::{FlushDeps, Platform};
use mt_stt::sigint::{install_sigint_handler, sigint_count};
use mt_stt::smoke::{SmokeDeps, run_files};
use mt_stt::speaker::detector_for;
use mt_stt::stdin_stop::listen_for_stop;
use mt_stt::stop::StopSignal;
use mt_stt::transcriber::{Transcriber, host_parallelism};
use mt_stt::wav;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Exit code for usage errors.
const EXIT_USAGE: u8 = 2;
/// Exit code for runtime failures.
const EXIT_FAILURE: u8 = 1;
/// Models directory relative to the crate root when no override is given.
const DEFAULT_MODELS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");

/// Human logs: stdout normally, stderr when stdout carries GUI JSON events.
#[derive(Clone, Copy)]
struct StdLog {
    to_stderr: bool,
}

impl LogSink for StdLog {
    fn log(&self, line: &str) {
        if self.to_stderr {
            let _ = writeln!(io::stderr(), "{line}");
        } else {
            let _ = writeln!(io::stdout(), "{line}");
        }
    }
}

/// Models directory: `--models-dir`, else `MT_MODELS_DIR`, else the project default.
fn models_dir(cli_dir: Option<PathBuf>, env: EnvLookup<'_>) -> PathBuf {
    cli_dir
        .or_else(|| mt_stt::config::model_dir_override(env))
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MODELS_DIR))
}

/// Non-cryptographic per-process entropy for the note title suffix (std only).
fn title_entropy() -> u64 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u128(nanos);
    hasher.finish()
}

/// Resolves and loads the configured engine, announcing the resolved one first (like Python).
fn load_engine(
    cli: &Cli,
    env: EnvLookup<'_>,
    config: &WorkerConfig,
    log: &dyn LogSink,
    events: &mut dyn EventSink,
) -> Result<Box<dyn Transcriber>, String> {
    let platform = EnginePlatform::host();
    let size = whisper_size(&config.whisper_model, &config.windows_whisper_model, cfg!(windows));
    let resolved = resolve_engine(&config.engine, platform).map_err(|error| error.to_string())?;
    let label = engine_label(resolved, size);
    events.emit(&GuiEvent::LoadingEngine { engine: label.clone() }).map_err(|error| error.to_string())?;
    log.log(&format!("🧠 Cargando motor local: {label}..."));
    let loader = ModelLoader {
        models_dir: models_dir(cli.models_dir.clone(), env),
        language: config.language.clone(),
        parallelism: host_parallelism(),
        whisper_size: size.to_string(),
    };
    let request = EngineRequest { requested: &config.engine, whisper_size: size };
    create_transcriber(request, platform, &loader, log).map(|(transcriber, _)| transcriber)
}

/// Shared session start: loading event, engine load, note header and ready event.
fn start_session(
    cli: &Cli,
    env: EnvLookup<'_>,
    config: &WorkerConfig,
    log: &dyn LogSink,
    events: &mut dyn EventSink,
) -> Result<(Box<dyn Transcriber>, PathBuf), String> {
    let started = Local::now();
    let title = note::note_title(&started, &note::title_suffix(title_entropy()));
    let note_path = note::output_path(config.output_file_override.clone(), &config.obsidian_dir, &title);
    note::ensure_parent_dir(&note_path).map_err(|error| error.to_string())?;

    let transcriber = load_engine(cli, env, config, log, events)?;
    note::write_header(&note_path, &started).map_err(|error| error.to_string())?;
    events
        .emit(&GuiEvent::Ready {
            file_path: note_path.display().to_string(),
            engine: transcriber.name().into(),
        })
        .map_err(|error| error.to_string())?;
    Ok((transcriber, note_path))
}

/// Runs one WAV smoke session. Returns a user-facing error message on failure.
fn run_smoke(cli: &Cli, env: EnvLookup<'_>, log: &dyn LogSink, events: &mut dyn EventSink) -> Result<(), String> {
    let config = WorkerConfig::from_env(env, &home_dir(env), cfg!(windows));
    let (transcriber, note_path) = start_session(cli, env, &config, log, events)?;

    let files = cli
        .wav_paths
        .iter()
        .map(|path| wav::read_mono_16k(path).map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut detector = detector_for(config.speaker_markers);
    let mut deps = SmokeDeps {
        transcriber: transcriber.as_ref(),
        detector: detector.as_mut(),
        clock: &SystemClock,
        log,
        events,
        platform: Platform { is_windows: cfg!(windows), speaker_markers: config.speaker_markers },
    };
    run_files(&files, &note_path, &mut deps).map_err(|error| error.to_string())
}

/// What both live captures need from the session.
struct LiveInput<'a> {
    cli: &'a Cli,
    env: EnvLookup<'a>,
    config: &'a WorkerConfig,
    transcriber: &'a dyn Transcriber,
    note_path: &'a Path,
    log: StdLog,
}

/// Runs a live session. A capture failure is reported as `error` + `finished`, like Python.
fn run_live(cli: &Cli, env: EnvLookup<'_>, log: StdLog, events: &mut dyn EventSink) -> Result<(), String> {
    let config = WorkerConfig::from_env(env, &home_dir(env), cfg!(windows));
    let (transcriber, note_path) = start_session(cli, env, &config, &log, events)?;
    log.log(&format!("{LOG_SAVING_TO_PREFIX}{}", note_path.display()));
    let input =
        LiveInput { cli, env, config: &config, transcriber: transcriber.as_ref(), note_path: &note_path, log };
    let errors = if cfg!(windows) { capture_windows(&input, events)? } else { capture_macos(&input, events)? };
    for message in errors {
        let _ = events.emit(&GuiEvent::Error { message: message.clone() });
        log.log(&format!("❌ {message}"));
    }
    log.log(LOG_FINALIZED);
    events
        .emit(&GuiEvent::Finished { file_path: note_path.display().to_string() })
        .map_err(|error| error.to_string())
}

/// Captures with the macOS helper until the session stops. Returns the capture errors.
fn capture_macos(input: &LiveInput<'_>, events: &mut dyn EventSink) -> Result<Vec<String>, String> {
    let LiveInput { cli, env, config, transcriber, note_path, log } = *input;
    log.log(macos::LOG_CAPTURING_BANNER);
    let helper_path = helper::resolve_helper_path(
        cli.mac_audio_helper.as_deref(),
        config.mac_audio_helper.as_deref(),
        &models_dir(cli.models_dir.clone(), env),
    );
    let stop = StopSignal::new();
    let force = StopSignal::new();
    let ui_stop = Arc::new(StopSignal::new());
    spawn_stdin_listener(Arc::clone(&ui_stop));
    install_sigint_handler();

    let gains = MixGains { system: config.mac_system_gain, microphone: config.mac_microphone_gain };
    let mut detector = detector_for(config.speaker_markers);
    let mut run = LiveRun {
        session: LiveSession::new(gains),
        engine_name: transcriber.name().into(),
        note_path,
        transcriber,
        detector: detector.as_mut(),
        clock: &SystemClock,
        log: &log,
        events,
        platform: Platform { is_windows: false, speaker_markers: config.speaker_markers },
        stop: &stop,
        force: &force,
        ui_stop: &ui_stop,
        gains,
        stop_timeout: helper::DEFAULT_STOP_TIMEOUT,
        poll_timeout: macos::POLL_TIMEOUT,
    };
    match macos::run_macos_capture(&mut run, &helper_path, &SystemMono, &sigint_count) {
        Ok(()) => Ok(Vec::new()),
        Err(LiveError::Capture(error)) => Ok(vec![format!("{}{error}", macos::CAPTURE_ERROR_PREFIX)]),
        Err(LiveError::Flush(error)) => Err(error.to_string()),
    }
}

/// Microphone and speaker chosen in the settings.
fn device_names(config: &WorkerConfig) -> DeviceNames {
    DeviceNames { microphone: config.windows_microphone.clone(), speaker: config.windows_speaker.clone() }
}

/// Captures with WASAPI until the session stops. Returns the capture errors.
fn capture_windows(input: &LiveInput<'_>, events: &mut dyn EventSink) -> Result<Vec<String>, String> {
    let LiveInput { cli, config, transcriber, note_path, log, .. } = *input;
    log.log(windows_session::LOG_CAPTURING_BANNER);
    let settings =
        CaptureSettings { names: device_names(config), buffer_seconds: config.windows_buffer_seconds };
    let stop = StopSignal::new();
    let ui_stop = Arc::new(StopSignal::new());
    if cli.gui_events {
        spawn_stdin_listener(Arc::clone(&ui_stop));
    }
    install_sigint_handler();
    let stop_requested = || ui_stop.is_requested() || sigint_count() > 0;
    // The capture also watches the user's stop, because a block may be transcribing meanwhile.
    let stopped = || stop.is_requested() || stop_requested();

    let shared_log: SharedLog = Arc::new(log);
    let mut detector = detector_for(config.speaker_markers);
    let mut deps = FlushDeps {
        transcriber,
        detector: detector.as_mut(),
        clock: &SystemClock,
        log: &log,
        events,
        note_path,
        platform: Platform { is_windows: true, speaker_markers: config.speaker_markers },
    };
    let errors = windows_session::run_session(
        |output| {
            windows_session::capture_with_retries(
                |errors| capture(connect, &settings, &shared_log, &output, &stopped, errors),
                &stop,
                |duration| sleep_unless_stopped(duration, &stop),
                &*shared_log,
            )
        },
        &mut deps,
        &SystemMono,
        &stop,
        &stop_requested,
    )
    .map_err(|error| error.to_string())?;
    Ok(errors.into_iter().map(|error| format!("{}{error}", windows_session::CAPTURE_ERROR_PREFIX)).collect())
}

/// Runs `--list-devices` or `--check`, which need neither an engine nor a note.
fn run_device_mode(mode: DeviceMode, env: EnvLookup<'_>) -> ExitCode {
    match mode {
        DeviceMode::List => {
            // Stdout carries only the JSON line.
            println!("{}", listing_json(&list_devices(connect, &StdLog { to_stderr: true })));
            ExitCode::SUCCESS
        }
        DeviceMode::Check => {
            let config = WorkerConfig::from_env(env, &home_dir(env), cfg!(windows));
            let log: SharedLog = Arc::new(StdLog { to_stderr: false });
            // Nothing is transcribed: the windows are dropped.
            let (output, _) = window_queue();
            install_sigint_handler();
            let started = Instant::now();
            let result = run_check(
                device_names(&config),
                |settings, duration, errors| {
                    let stopped = || started.elapsed() >= duration || sigint_count() > 0;
                    capture(connect, settings, &log, &output, &stopped, errors)
                },
                &*log,
            );
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("❌ {error}");
                    ExitCode::from(EXIT_FAILURE)
                }
            }
        }
    }
}

/// Starts the stdin STOP listener on a detached thread; `STOP`/EOF latches the given signal.
fn spawn_stdin_listener(stop: Arc<StopSignal>) {
    std::thread::spawn(move || {
        listen_for_stop(&mut io::stdin().lock(), || {
            stop.request();
        });
    });
}

fn fail(events: &mut dyn EventSink, message: String) -> ExitCode {
    let _ = events.emit(&GuiEvent::Error { message: message.clone() });
    eprintln!("❌ {message}");
    ExitCode::from(EXIT_FAILURE)
}

fn main() -> ExitCode {
    let cli = cli::parse(std::env::args().skip(1));
    let env = |name: &str| std::env::var(name).ok();
    match cli.device_mode() {
        Ok(None) => {}
        Ok(Some(mode)) => return run_device_mode(mode, &env),
        Err(error) => {
            eprintln!("❌ {error}\n{USAGE}");
            return ExitCode::from(EXIT_USAGE);
        }
    }

    let log = StdLog { to_stderr: cli.gui_events };
    let mut events: Box<dyn EventSink> = if cli.gui_events {
        Box::new(JsonLineSink::new(true, io::stdout()))
    } else {
        Box::new(NullSink)
    };
    let result = if !cli.wav_paths.is_empty() {
        run_smoke(&cli, &env, &log, events.as_mut())
    } else if cfg!(any(target_os = "macos", windows)) {
        run_live(&cli, &env, log, events.as_mut())
    } else {
        eprintln!("{USAGE}");
        return ExitCode::from(EXIT_USAGE);
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => fail(events.as_mut(), message),
    }
}

//! `mt-stt-worker`: worker entry point. Runs the TinyASR engine over `--wav` files (smoke mode)
//! or, on macOS without `--wav`, over the live ScreenCaptureKit helper.

use chrono::Local;
use mt_stt::capture::helper;
use mt_stt::capture::live::LiveSession;
use mt_stt::capture::macos::{self, LiveError, LiveRun};
use mt_stt::capture::mixer::MixGains;
use mt_stt::cli::{self, Cli};
#[cfg(not(target_os = "macos"))]
use mt_stt::cli::USAGE;
use mt_stt::clock::{LogSink, SystemClock, SystemMono};
use mt_stt::config::{WorkerConfig, home_dir};
use mt_stt::env::EnvLookup;
use mt_stt::note;
use mt_stt::protocol::{EventSink, GuiEvent, JsonLineSink, NullSink};
use mt_stt::session::Platform;
use mt_stt::smoke::{SmokeDeps, run_files};
use mt_stt::speaker::NoSpeakerChanges;
use mt_stt::stdin_stop::listen_for_stop;
use mt_stt::stop::StopSignal;
use mt_stt::tinyasr::{ENGINE_NAME, TinyAsrTranscriber, host_parallelism};
use mt_stt::transcriber::Transcriber;
use mt_stt::wav;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Exit code for usage errors.
#[cfg(not(target_os = "macos"))]
const EXIT_USAGE: u8 = 2;
/// Exit code for runtime failures.
const EXIT_FAILURE: u8 = 1;
/// Models directory relative to the crate root when no override is given.
const DEFAULT_MODELS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");

/// Human logs: stdout normally, stderr when stdout carries GUI JSON events.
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

/// Shared session start: loading event, engine load and note header.
fn start_session(
    cli: &Cli,
    env: EnvLookup<'_>,
    config: &WorkerConfig,
    log: &dyn LogSink,
    events: &mut dyn EventSink,
) -> Result<(TinyAsrTranscriber, PathBuf), String> {
    let started = Local::now();
    let title = note::note_title(&started, &note::title_suffix(title_entropy()));
    let note_path = note::output_path(config.output_file_override.clone(), &config.obsidian_dir, &title);
    note::ensure_parent_dir(&note_path).map_err(|error| error.to_string())?;

    events
        .emit(&GuiEvent::LoadingEngine { engine: ENGINE_NAME.into() })
        .map_err(|error| error.to_string())?;
    log.log(&format!("🧠 Cargando motor local: {ENGINE_NAME}..."));
    let transcriber = TinyAsrTranscriber::load(
        &models_dir(cli.models_dir.clone(), env),
        config.language.as_deref(),
        host_parallelism(),
    )
    .map_err(|error| error.to_string())?;
    note::write_header(&note_path, &started).map_err(|error| error.to_string())?;
    Ok((transcriber, note_path))
}

/// Runs one WAV smoke session. Returns a user-facing error message on failure.
fn run_smoke(cli: &Cli, env: EnvLookup<'_>, log: &dyn LogSink, events: &mut dyn EventSink) -> Result<(), String> {
    let config = WorkerConfig::from_env(env, &home_dir(env), cfg!(windows));
    let (transcriber, note_path) = start_session(cli, env, &config, log, events)?;
    events
        .emit(&GuiEvent::Ready {
            file_path: note_path.display().to_string(),
            engine: transcriber.name().into(),
        })
        .map_err(|error| error.to_string())?;

    let files = cli
        .wav_paths
        .iter()
        .map(|path| wav::read_mono_16k(path).map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut detector = NoSpeakerChanges;
    let mut deps = SmokeDeps {
        transcriber: &transcriber,
        detector: &mut detector,
        clock: &SystemClock,
        log,
        events,
        platform: Platform { is_windows: cfg!(windows), speaker_markers: config.speaker_markers },
    };
    run_files(&files, &note_path, &mut deps).map_err(|error| error.to_string())
}

/// Outcome of the live run: a capture failure is reported as `error` + `finished`, like Python.
fn run_live(cli: &Cli, env: EnvLookup<'_>, log: &dyn LogSink, events: &mut dyn EventSink) -> Result<(), String> {
    let config = WorkerConfig::from_env(env, &home_dir(env), cfg!(windows));
    let (transcriber, note_path) = start_session(cli, env, &config, log, events)?;
    events
        .emit(&GuiEvent::Ready {
            file_path: note_path.display().to_string(),
            engine: transcriber.name().into(),
        })
        .map_err(|error| error.to_string())?;
    log.log(&format!("{}{}", macos::LOG_SAVING_TO_PREFIX, note_path.display()));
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
    macos::install_sigint_handler();

    let gains = MixGains { system: config.mac_system_gain, microphone: config.mac_microphone_gain };
    let mut detector = NoSpeakerChanges;
    let mut run = LiveRun {
        session: LiveSession::new(gains),
        engine_name: ENGINE_NAME.into(),
        note_path: &note_path,
        transcriber: &transcriber,
        detector: &mut detector,
        clock: &SystemClock,
        log,
        events,
        platform: Platform { is_windows: false, speaker_markers: config.speaker_markers },
        stop: &stop,
        force: &force,
        ui_stop: &ui_stop,
        gains,
        stop_timeout: helper::DEFAULT_STOP_TIMEOUT,
        poll_timeout: macos::POLL_TIMEOUT,
    };
    let interrupts: &dyn Fn() -> u64 = &macos::sigint_count;
    match macos::run_macos_capture(&mut run, &helper_path, &SystemMono, interrupts) {
        Ok(()) => {}
        Err(LiveError::Capture(error)) => {
            let message = format!("{}{}", macos::CAPTURE_ERROR_PREFIX, error);
            let _ = events.emit(&GuiEvent::Error { message: message.clone() });
            log.log(&format!("❌ {message}"));
        }
        Err(LiveError::Flush(error)) => return Err(error.to_string()),
    }
    log.log(macos::LOG_FINALIZED);
    events
        .emit(&GuiEvent::Finished { file_path: note_path.display().to_string() })
        .map_err(|error| error.to_string())?;
    Ok(())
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
    let log = StdLog { to_stderr: cli.gui_events };
    let mut events: Box<dyn EventSink> = if cli.gui_events {
        Box::new(JsonLineSink::new(true, io::stdout()))
    } else {
        Box::new(NullSink)
    };
    let env = |name: &str| std::env::var(name).ok();

    if !cli.wav_paths.is_empty() {
        return match run_smoke(&cli, &env, &log, events.as_mut()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => fail(events.as_mut(), message),
        };
    }

    #[cfg(target_os = "macos")]
    {
        match run_live(&cli, &env, &log, events.as_mut()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => fail(events.as_mut(), message),
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        eprintln!("{USAGE}");
        ExitCode::from(EXIT_USAGE)
    }
}

//! `mt-stt-worker`: F1 entry point. Runs the TinyASR engine over `--wav` inputs;
//! live capture arrives in F2/F3.

use chrono::Local;
use mt_stt::cli::{self, Cli, USAGE};
use mt_stt::clock::{LogSink, SystemClock};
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
    use std::hash::{BuildHasher, Hasher, RandomState};
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u128(nanos);
    hasher.finish()
}

/// Runs one smoke session. Returns a user-facing error message on failure.
fn run_smoke(cli: &Cli, env: EnvLookup<'_>, log: &dyn LogSink, events: &mut dyn EventSink) -> Result<(), String> {
    let to_err = |e: &dyn std::fmt::Display| e.to_string();
    let config = WorkerConfig::from_env(env, &home_dir(env), cfg!(windows));
    let started = Local::now();
    let title = note::note_title(&started, &note::title_suffix(title_entropy()));
    let note_path = note::output_path(config.output_file_override.clone(), &config.obsidian_dir, &title);
    note::ensure_parent_dir(&note_path).map_err(|e| to_err(&e))?;

    events.emit(&GuiEvent::LoadingEngine { engine: ENGINE_NAME.into() }).map_err(|e| to_err(&e))?;
    log.log(&format!("🧠 Cargando motor local: {ENGINE_NAME}..."));
    let transcriber = TinyAsrTranscriber::load(
        &models_dir(cli.models_dir.clone(), env),
        config.language.as_deref(),
        host_parallelism(),
    )
    .map_err(|e| to_err(&e))?;
    note::write_header(&note_path, &started).map_err(|e| to_err(&e))?;
    events
        .emit(&GuiEvent::Ready { file_path: note_path.display().to_string(), engine: transcriber.name().into() })
        .map_err(|e| to_err(&e))?;

    let files = cli
        .wav_paths
        .iter()
        .map(|path| wav::read_mono_16k(path).map_err(|e| to_err(&e)))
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
    run_files(&files, &note_path, &mut deps).map_err(|e| to_err(&e))
}

/// Starts the stdin STOP listener on a detached thread. A STOP line or EOF latches `stop`;
/// F1 has no live capture to interrupt, so the smoke run ends on its own and the listener
/// never blocks process exit. F2/F3 will consume the latched signal.
fn spawn_stdin_listener(stop: Arc<StopSignal>) {
    std::thread::spawn(move || {
        listen_for_stop(&mut io::stdin().lock(), || {
            stop.request();
        });
    });
}

fn main() -> ExitCode {
    let cli = cli::parse(std::env::args().skip(1));
    if cli.wav_paths.is_empty() {
        eprintln!("{USAGE}");
        return ExitCode::from(EXIT_USAGE);
    }

    let log = StdLog { to_stderr: cli.gui_events };
    let mut events: Box<dyn EventSink> = if cli.gui_events {
        Box::new(JsonLineSink::new(true, io::stdout()))
    } else {
        Box::new(NullSink)
    };
    let stop = Arc::new(StopSignal::new());
    spawn_stdin_listener(Arc::clone(&stop));
    let env = |name: &str| std::env::var(name).ok();

    match run_smoke(&cli, &env, &log, events.as_mut()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            let _ = events.emit(&GuiEvent::Error { message: message.clone() });
            eprintln!("❌ {message}");
            ExitCode::from(EXIT_FAILURE)
        }
    }
}

//! Speech-to-text provisioning: engine resolution, the Python runtime and model locations, the
//! status of the currently selected engine, and an install flow that prepares only that engine.

use std::collections::VecDeque;
use std::env;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use mt_core::{AppSettings, SttEngine, WhisperSize};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter, Manager};

/// SHA-256 of the pinned `whistle.cact`.
pub const WHISTLE_SHA256: &str = "b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb";
/// Pinned Hugging Face URL for `whistle.cact`.
pub const WHISTLE_URL: &str = "https://huggingface.co/Cactus-Compute/whistle/resolve/b358ddadd89b7a713b5aa131f23032d3cca1b251/whistle.cact";
/// Model file name expected by `transcription_engines.py`.
pub const WHISTLE_FILE: &str = "whistle.cact";
/// Hugging Face repository of the Qwen3-ASR 0.6B int8 bundle for sherpa-onnx.
pub const QWEN3_ASR_REPO: &str = "csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25";
/// Pinned revision of [`QWEN3_ASR_REPO`].
pub const QWEN3_ASR_REVISION: &str = "68818b2313fe77bd06f6a7c5068ff3ef59d02b8a";
/// Folder under the models directory that holds the bundle; matches `transcription_engines.py`.
pub const QWEN3_ASR_DIR: &str = "qwen3-asr-0.6b";
/// Bundle files, relative to [`QWEN3_ASR_DIR`], with their pinned SHA-256.
pub const QWEN3_ASR_FILES: [(&str, &str); 6] = [
    (
        "conv_frontend.onnx",
        "d22dc4423e0940e49884e903d2ea2f7e5567c14fc1aed97e4e26d6b8f208ef9e",
    ),
    (
        "encoder.int8.onnx",
        "60748d3e6744a57c9c91e1b17424a6c2990567e8adceb0783940c03ed98fa9d9",
    ),
    (
        "decoder.int8.onnx",
        "4f6885be5959ae26af3089d38ee7972c5fafbeeb1cf8d5e76eab6d8b61ca5771",
    ),
    (
        "tokenizer/vocab.json",
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    ),
    (
        "tokenizer/tokenizer_config.json",
        "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
    ),
    (
        "tokenizer/merges.txt",
        "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    ),
];

const PROGRESS_EVENT: &str = "stt-provision-progress";
const DEV_MARKER: &str = "meeting_transcriber.py";
/// Device listing script, run with `--list-devices` to print one JSON line.
const WINDOWS_AUDIO_SCRIPT: &str = "windows_audio.py";
/// Shown for the device list off Windows, where WASAPI devices do not exist.
const NOT_WINDOWS_DETAIL: &str = "Solo disponible en Windows.";
/// Shown when the device list cannot run because the transcription engine is not installed.
const ENGINE_MISSING_DETAIL: &str = "Instala primero el motor de transcripción para listar los dispositivos de audio.";
/// Shown when the device script prints nothing usable and writes nothing to stderr.
const DEVICE_OUTPUT_INVALID_DETAIL: &str = "windows_audio.py no devolvió una lista de dispositivos válida.";
/// Shown when the app-managed venv is older than 3.10 or has the wrong architecture.
const INCOMPATIBLE_RUNTIME_DETAIL: &str = "El entorno Python actual es incompatible (< 3.10 o arquitectura incorrecta); se recreará al instalar.";
/// Longest streamed installer line sent to the UI, in characters.
const PROGRESS_MAX_CHARS: usize = 160;
/// Minimum gap between streamed progress events, so the UI stays responsive.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(100);
/// Trailing output lines quoted when a streamed command fails.
const FAILURE_TAIL_LINES: usize = 5;
const RUNTIME_DIR: &str = "python-runtime";
/// Official bootstrap script for pip, the last resort when every venv path leaves pip missing.
const GET_PIP_URL: &str = "https://bootstrap.pypa.io/get-pip.py";
const MODELS_DIR: &str = "stt-models";
/// Exit 0 only when the selected faster-whisper model is already in the local cache.
const WHISPER_CACHE_CHECK: &str = "import os, sys; os.environ['HF_HUB_OFFLINE'] = '1'; from faster_whisper.utils import download_model; sys.exit(0 if download_model(sys.argv[1], local_files_only=True) else 1)";
/// Downloads and loads the selected faster-whisper model, as the installers do.
const WHISPER_PREFETCH: &str = "import sys; from faster_whisper import WhisperModel; WhisperModel(sys.argv[1], device='cpu', compute_type='int8')";
/// Whistle runs on the Needle 3 engine. This resolves its `libneedle` library without the
/// `needle fetch` CLI, which fails when an unrelated generation wheel is unpublished upstream.
const NEEDLE_ENGINE_PREPARE: &str = r#"
import os, shutil, sys
from needle.agent import fetch
generation = 3
version = fetch.engine_version(generation)
cache = fetch.cache_dir(generation)
lib = os.path.join(cache, fetch.lib_name(generation))

def usable(path):
    return bool(path) and os.path.isfile(path)

if not usable(lib):
    home = os.path.expanduser("~")
    candidates = [
        os.environ.get("NEEDLE3_LIB_PATH"),
        os.environ.get("NEEDLE_LIB_PATH"),
        os.path.join(home, ".cache", "cactus-needle", "v3", version, fetch.lib_name(generation)),
    ]
    for candidate in candidates:
        if usable(candidate):
            os.makedirs(cache, exist_ok=True)
            shutil.copy2(candidate, lib)
            print("Motor reutilizado desde " + candidate)
            break

if not usable(lib):
    try:
        fetch.fetch_library(version, cache, generation=generation)
    except Exception as error:
        print("No se pudo obtener el motor de Whistle: " + type(error).__name__ + ": " + str(error))
        sys.exit(3)

print("Motor listo: " + lib)
"#;
/// Succeeds only when the Needle 3 engine library is already available locally.
const NEEDLE_ENGINE_READY: &str = r#"
import os, sys
from needle.agent import fetch
generation = 3
lib = os.path.join(fetch.cache_dir(generation), fetch.lib_name(generation))
override = os.environ.get("NEEDLE3_LIB_PATH") or os.environ.get("NEEDLE_LIB_PATH")
sys.exit(0 if (override and os.path.isfile(override)) or os.path.isfile(lib) else 1)
"#;
/// Loads Whistle for real, which is exactly what the transcriber does at session start.
const NEEDLE_WHISTLE_LOAD: &str = r#"
import sys
from needle import Whistle
model = Whistle(weights=sys.argv[1])
close = getattr(model, "close", None)
if callable(close):
    close()
print("Whistle cargado")
"#;

/// Locations the STT engine needs, resolved once per call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SttPaths {
    /// Folder holding `meeting_transcriber.py` and its helper scripts.
    pub script_dir: PathBuf,
    /// Python interpreter that runs the worker and the engine checks.
    pub python_exe: PathBuf,
    /// Folder holding `whistle.cact`; `MT_MODELS_DIR` for the worker.
    pub models_dir: PathBuf,
    /// Isolated virtualenv folder used when no development venv exists.
    pub runtime_dir: PathBuf,
}

/// Status of the currently selected engine and model only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SttModelStatus {
    pub installed: bool,
    pub engine: &'static str,
    pub model_label: String,
    pub detail: String,
    pub python_ready: bool,
    pub models_dir: String,
}

/// Audio devices reported by `windows_audio.py`. `detail` explains why a list is empty, when it is.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WindowsAudioDevices {
    pub microphones: Vec<String>,
    pub speakers: Vec<String>,
    pub detail: Option<String>,
}

/// The `--list-devices` line printed by `windows_audio.py`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DeviceReport {
    #[serde(default)]
    microphones: Vec<String>,
    #[serde(default)]
    speakers: Vec<String>,
    error: Option<String>,
}

/// Payload of the `stt-provision-progress` event.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ProvisionProgress {
    phase: &'static str,
    message: String,
    percent: Option<f64>,
}

/// Maps the requested engine to the one that will run. `auto` picks Qwen3-ASR on Windows x64,
/// Whistle on macOS arm64, and Whisper elsewhere, as `transcription_engines.resolve_engine` does.
pub fn resolve_effective_engine(engine: SttEngine) -> &'static str {
    match engine {
        SttEngine::Whistle => "whistle",
        SttEngine::Whisper => "whisper",
        SttEngine::Qwen3Asr => "qwen3_asr",
        SttEngine::Auto => auto_engine(std::env::consts::OS, std::env::consts::ARCH),
    }
}

fn auto_engine(os: &str, arch: &str) -> &'static str {
    match (os, arch) {
        ("windows", "x86_64") => "qwen3_asr",
        ("macos", "aarch64") => "whistle",
        _ => "whisper",
    }
}

/// Finds the script folder, the Python interpreter, and the models folder. A development checkout
/// is used when `meeting_transcriber.py` sits in the current directory or its parent.
pub fn resolve_python_and_paths(app: &AppHandle) -> Result<SttPaths, String> {
    let cwd = std::env::current_dir().map_err(io_error)?;
    let data_dir = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("No se pudo localizar la carpeta de datos: {e}"))?;
    let resource_dir = app
        .path()
        .resource_dir()
        .map_err(|e| format!("No se pudo localizar los recursos de la app: {e}"))?;
    Ok(layout(find_dev_root(&cwd), resource_dir, data_dir))
}

fn find_dev_root(cwd: &Path) -> Option<PathBuf> {
    [Some(cwd), cwd.parent()]
        .into_iter()
        .flatten()
        .find(|dir| dir.join(DEV_MARKER).is_file())
        .map(Path::to_path_buf)
}

fn layout(dev_root: Option<PathBuf>, resource_dir: PathBuf, data_dir: PathBuf) -> SttPaths {
    let runtime_dir = data_dir.join(RUNTIME_DIR);
    let dev_python = dev_root
        .as_deref()
        .map(dev_venv_python)
        .filter(|path| path.is_file());
    let python_exe = dev_python.unwrap_or_else(|| runtime_dir.join(python_relative()));
    let dev_models = dev_root
        .as_deref()
        .map(|root| root.join("models"))
        .filter(|models| models.join(WHISTLE_FILE).is_file());
    let models_dir = dev_models.unwrap_or_else(|| data_dir.join(MODELS_DIR));
    let script_dir = dev_root.unwrap_or(resource_dir);
    SttPaths {
        script_dir,
        python_exe,
        models_dir,
        runtime_dir,
    }
}

/// Interpreter path relative to a virtualenv root.
fn python_relative() -> &'static str {
    if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    }
}

fn dev_venv_python(repo_root: &Path) -> PathBuf {
    repo_root.join("venv").join(python_relative())
}

/// Builds a child process that does not open a console window on Windows.
pub(crate) fn hidden_command(program: impl AsRef<OsStr>) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let mut command = Command::new(program);
        command.creation_flags(CREATE_NO_WINDOW);
        command
    }
    #[cfg(not(windows))]
    {
        Command::new(program)
    }
}

/// Stable label used in settings, the `WHISPER_MODEL` env var, and faster-whisper model names.
pub(crate) fn whisper_size_name(size: WhisperSize) -> &'static str {
    match size {
        WhisperSize::Tiny => "tiny",
        WhisperSize::Base => "base",
        WhisperSize::Small => "small",
        WhisperSize::Medium => "medium",
    }
}

/// Reports the status of the selected engine only: Whistle needs its model and the `needle`
/// package; Whisper needs the selected size cached. Never checks the other engine.
#[tauri::command]
pub async fn stt_model_status(
    app: AppHandle,
    settings: AppSettings,
) -> Result<SttModelStatus, String> {
    let paths = resolve_python_and_paths(&app)?;
    blocking(move || Ok(probe_status(&paths, &settings))).await
}

/// Lists the WASAPI microphones and speakers through `windows_audio.py --list-devices`. Never fails:
/// a missing engine, a failed run, or unreadable output gives empty lists with an explanation.
#[tauri::command]
pub async fn list_windows_audio_devices(app: AppHandle) -> Result<WindowsAudioDevices, String> {
    if !cfg!(windows) {
        return Ok(non_windows_devices());
    }
    let paths = match resolve_python_and_paths(&app) {
        Ok(paths) => paths,
        Err(detail) => return Ok(unavailable_devices(detail)),
    };
    blocking(move || Ok(query_windows_audio_devices(&paths))).await
}

/// The device list off Windows: empty, with the reason.
fn non_windows_devices() -> WindowsAudioDevices {
    unavailable_devices(NOT_WINDOWS_DETAIL.to_string())
}

fn unavailable_devices(detail: String) -> WindowsAudioDevices {
    WindowsAudioDevices {
        microphones: Vec::new(),
        speakers: Vec::new(),
        detail: Some(detail),
    }
}

/// Runs the device script with the engine interpreter and parses its JSON line. A non-zero exit or
/// unreadable output gives empty lists with the stderr tail as the detail.
fn query_windows_audio_devices(paths: &SttPaths) -> WindowsAudioDevices {
    let script = paths.script_dir.join(WINDOWS_AUDIO_SCRIPT);
    if !script.is_file() || !paths.python_exe.is_file() {
        return unavailable_devices(ENGINE_MISSING_DETAIL.to_string());
    }
    let mut command = hidden_command(&paths.python_exe);
    command.arg(&script).arg("--list-devices").stdin(Stdio::null());
    let output = match command.output() {
        Ok(output) => output,
        Err(error) => {
            return unavailable_devices(format!("No se pudo listar los dispositivos: {error}"));
        }
    };
    if !output.status.success() {
        return unavailable_devices(stderr_detail(&output.stderr, DEVICE_OUTPUT_INVALID_DETAIL));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_devices_json(&stdout)
        .unwrap_or_else(|| unavailable_devices(stderr_detail(&output.stderr, DEVICE_OUTPUT_INVALID_DETAIL)))
}

/// Parses the last non-empty line of `stdout` as the device report. Earlier lines are ignored, so
/// stray output before the JSON line does not break the list. `None` when that line is not valid JSON.
fn parse_devices_json(stdout: &str) -> Option<WindowsAudioDevices> {
    let line = stdout.lines().map(str::trim).rfind(|line| !line.is_empty())?;
    let report: DeviceReport = serde_json::from_str(line).ok()?;
    Some(WindowsAudioDevices {
        microphones: clean_names(report.microphones),
        speakers: clean_names(report.speakers),
        detail: report
            .error
            .map(|error| error.trim().to_string())
            .filter(|error| !error.is_empty()),
    })
}

/// Trims each device name and drops the empty ones.
fn clean_names(names: Vec<String>) -> Vec<String> {
    names
        .into_iter()
        .map(|name| name.trim().to_string())
        .filter(|name| !name.is_empty())
        .collect()
}

/// The stderr tail when there is one, otherwise `fallback`.
fn stderr_detail(stderr: &[u8], fallback: &str) -> String {
    let tail = stderr_tail(stderr);
    if tail.is_empty() {
        fallback.to_string()
    } else {
        tail
    }
}

/// Creates the isolated venv when no interpreter exists, installs the pinned STT packages, and
/// then downloads only the selected engine and model.
#[tauri::command]
pub async fn install_selected_stt_model(
    app: AppHandle,
    settings: AppSettings,
) -> Result<SttModelStatus, String> {
    let paths = resolve_python_and_paths(&app)?;
    let engine = resolve_effective_engine(settings.stt_engine);

    // A managed venv that is too old or has the wrong architecture is replaced, never reused.
    let runtime_check = paths.clone();
    let venv_created = blocking(move || {
        if incompatible_managed_runtime(&runtime_check) {
            fs::remove_dir_all(&runtime_check.runtime_dir).map_err(io_error)?;
        }
        Ok(!runtime_check.python_exe.is_file())
    })
    .await?;
    if venv_created {
        emit_progress(&app, "venv", "Creando el entorno Python aislado…", Some(10.0));
        let runtime_dir = paths.runtime_dir.clone();
        blocking(move || create_venv(&runtime_dir)).await?;
    }

    let python = paths.python_exe.clone();
    let speaker_markers = settings.speaker_markers;
    let deps_ready = blocking(move || {
        Ok(engine_import_ready(&python, engine)
            && (!speaker_markers || python_check(&python, "import librosa", &[], &[])))
    })
    .await?;
    if venv_created || !deps_ready {
        emit_progress(&app, "requirements", "Instalando dependencias de Python…", Some(25.0));
        let packages = packages_for_engine(engine, speaker_markers, cfg!(windows));
        let install_app = app.clone();
        let install_paths = paths.clone();
        blocking(move || install_packages(&install_app, &install_paths, &packages)).await?;
    }

    match engine {
        "whistle" => install_whistle(&app, &paths).await?,
        "qwen3_asr" => install_qwen3_asr(&app, &paths).await?,
        _ => install_whisper(&app, &paths, settings.whisper_model).await?,
    }

    emit_progress(&app, "verify", "Verificando el motor seleccionado…", Some(95.0));
    let check_paths = paths.clone();
    let check_settings = settings.clone();
    let status = blocking(move || Ok(probe_status(&check_paths, &check_settings))).await?;
    if !status.installed {
        return Err(format!("El motor no quedó listo: {}", status.detail));
    }
    emit_progress(&app, "done", "Motor STT listo.", Some(100.0));
    Ok(status)
}

fn probe_status(paths: &SttPaths, settings: &AppSettings) -> SttModelStatus {
    let engine = resolve_effective_engine(settings.stt_engine);
    let incompatible = incompatible_managed_runtime(paths);
    let python_ready = paths.python_exe.is_file() && !incompatible;
    let models_dir = paths.models_dir.display().to_string();

    let mut status = if engine == "whistle" {
        let needle_ready =
            python_ready && engine_import_ready(&paths.python_exe, engine) && needle_engine_ready(&paths.python_exe);
        whistle_status(
            models_dir,
            python_ready,
            whistle_model_sha(&paths.models_dir).as_deref(),
            needle_ready,
        )
    } else if engine == "qwen3_asr" {
        let pending = qwen3_asr_pending(&paths.models_dir);
        let missing: Vec<&str> = pending.iter().map(|(rel, _)| *rel).collect();
        let sherpa_ready = python_ready && engine_import_ready(&paths.python_exe, engine);
        qwen3_asr_status(models_dir, python_ready, &missing, sherpa_ready)
    } else {
        let size = whisper_size_name(settings.whisper_model);
        let cached = python_ready
            && python_check(&paths.python_exe, WHISPER_CACHE_CHECK, &[size], &[]);
        whisper_status(models_dir, python_ready, settings.whisper_model, cached)
    };
    if incompatible {
        status.installed = false;
        status.python_ready = false;
        status.detail = INCOMPATIBLE_RUNTIME_DETAIL.to_string();
    }
    status
}

fn whistle_status(
    models_dir: String,
    python_ready: bool,
    model_sha256: Option<&str>,
    needle_ready: bool,
) -> SttModelStatus {
    let model_ready = model_sha256.is_some_and(|hash| hash.eq_ignore_ascii_case(WHISTLE_SHA256));
    let detail = if !python_ready {
        "Falta el entorno Python del motor STT."
    } else if !model_ready {
        "Falta whistle.cact o su SHA-256 no coincide."
    } else if !needle_ready {
        "Falta el motor local de Whistle (libneedle) en el entorno Python."
    } else {
        "Cactus Whistle listo."
    };
    SttModelStatus {
        installed: python_ready && model_ready && needle_ready,
        engine: "whistle",
        model_label: "Cactus Whistle".to_string(),
        detail: detail.to_string(),
        python_ready,
        models_dir,
    }
}

/// Status of the Qwen3-ASR bundle: every file must match its pinned SHA-256 and `sherpa_onnx`
/// must import. `missing` lists the bundle files that are absent or do not match.
fn qwen3_asr_status(
    models_dir: String,
    python_ready: bool,
    missing: &[&str],
    sherpa_ready: bool,
) -> SttModelStatus {
    let model_ready = missing.is_empty();
    let detail = if !python_ready {
        "Falta el entorno Python del motor STT.".to_string()
    } else if !model_ready {
        format!("Faltan o no coinciden con su SHA-256: {}.", missing.join(", "))
    } else if !sherpa_ready {
        "Falta sherpa-onnx en el entorno Python.".to_string()
    } else {
        "Qwen3-ASR 0.6B listo.".to_string()
    };
    SttModelStatus {
        installed: python_ready && model_ready && sherpa_ready,
        engine: "qwen3_asr",
        model_label: "Qwen3-ASR 0.6B".to_string(),
        detail,
        python_ready,
        models_dir,
    }
}

/// Bundle files that are absent or whose SHA-256 differs from the pin, with their pinned hash.
fn qwen3_asr_pending(models_dir: &Path) -> Vec<(&'static str, &'static str)> {
    let bundle = models_dir.join(QWEN3_ASR_DIR);
    QWEN3_ASR_FILES
        .iter()
        .copied()
        .filter(|&(rel, sha)| {
            let path = bundle.join(rel);
            !(path.is_file() && sha256_of(&path).is_ok_and(|actual| actual.eq_ignore_ascii_case(sha)))
        })
        .collect()
}

fn whisper_status(
    models_dir: String,
    python_ready: bool,
    size: WhisperSize,
    cached: bool,
) -> SttModelStatus {
    let label = whisper_size_name(size);
    let detail = if !python_ready {
        "Falta el entorno Python del motor STT.".to_string()
    } else if !cached {
        format!("El modelo Whisper {label} no está descargado.")
    } else {
        format!("Whisper {label} listo.")
    };
    SttModelStatus {
        installed: python_ready && cached,
        engine: "whisper",
        model_label: format!("faster-whisper {label}"),
        detail,
        python_ready,
        models_dir,
    }
}

/// SHA-256 of the installed `whistle.cact`, or `None` when the file is missing or unreadable.
fn whistle_model_sha(models_dir: &Path) -> Option<String> {
    let model = models_dir.join(WHISTLE_FILE);
    if !model.is_file() {
        return None;
    }
    sha256_of(&model).ok()
}

fn sha256_of(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher)?;
    Ok(to_hex(&hasher.finalize()))
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Whether the selected engine's Python package imports in `python`.
fn engine_import_ready(python: &Path, engine: &str) -> bool {
    if !python.is_file() {
        return false;
    }
    if engine == "whistle" {
        python_check(
            python,
            "import needle",
            &[],
            &[("NEEDLE_TELEMETRY", "0"), ("DO_NOT_TRACK", "1")],
        )
    } else if engine == "qwen3_asr" {
        python_check(python, "import sherpa_onnx", &[], &[])
    } else {
        python_check(python, "import faster_whisper", &[], &[])
    }
}

/// Runs a check command silently and reports whether it exited successfully.
pub(crate) fn python_check(python: &Path, code: &str, args: &[&str], env: &[(&str, &str)]) -> bool {
    hidden_command(python)
        .arg("-c")
        .arg(code)
        .args(args)
        .envs(env.iter().copied())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Whether the app-managed venv (the one under `runtime_dir`) exists but its interpreter is not a
/// Python >= 3.10 with the host architecture. Development venvs are never flagged.
fn incompatible_managed_runtime(paths: &SttPaths) -> bool {
    paths.python_exe.is_file()
        && is_managed_runtime(paths)
        && !crate::python_discovery::is_python_compatible(&paths.python_exe)
}

/// Whether the interpreter lives inside the app-managed runtime folder.
fn is_managed_runtime(paths: &SttPaths) -> bool {
    paths.python_exe.starts_with(&paths.runtime_dir)
}

/// Creates the isolated venv from the best native Python >= 3.10, then ensures it has `pip`.
fn create_venv(runtime_dir: &Path) -> Result<(), String> {
    if let Some(parent) = runtime_dir.parent() {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    let interpreter = crate::python_discovery::discover_python()?;
    provision_venv(&interpreter.executable, runtime_dir, GET_PIP_URL)
}

/// Builds the venv with a fallback chain, so a broken `ensurepip` (typical of the Microsoft Store
/// Python) does not abort the install. On total failure the error names the base interpreter, the
/// venv folder, and the last stderr line of every attempt, and the half-built folder is removed.
fn provision_venv(base: &Path, runtime_dir: &Path, get_pip_url: &str) -> Result<(), String> {
    let mut causes = Vec::new();
    if build_venv(base, runtime_dir, get_pip_url, &mut causes) {
        return Ok(());
    }
    let _ = fs::remove_dir_all(runtime_dir);
    Err(format!(
        "La creación del entorno Python falló (intérprete base {}, entorno {}): {}",
        base.display(),
        runtime_dir.display(),
        causes.join("; ")
    ))
}

/// Runs the attempts in order until `import pip` succeeds in the venv. Each failed attempt pushes
/// its cause onto `causes`. Returns whether the venv ends with a working pip.
fn build_venv(
    base: &Path,
    runtime_dir: &Path,
    get_pip_url: &str,
    causes: &mut Vec<String>,
) -> bool {
    let venv_python = runtime_dir.join(python_relative());

    // 1. Standard venv. 2. If it fails, retry without pip and bootstrap pip with ensurepip.
    let mut command = hidden_command(base);
    command.args(["-m", "venv"]).arg(runtime_dir);
    if !run_step(causes, "venv", command) {
        let _ = fs::remove_dir_all(runtime_dir);
        let mut command = hidden_command(base);
        command
            .args(["-m", "venv", "--without-pip"])
            .arg(runtime_dir);
        if !run_step(causes, "venv --without-pip", command) {
            return false;
        }
    }
    if pip_importable(&venv_python) {
        return true;
    }
    let mut command = hidden_command(&venv_python);
    command.args(["-m", "ensurepip", "--upgrade", "--default-pip"]);
    run_step(causes, "ensurepip", command);
    if pip_importable(&venv_python) {
        return true;
    }

    // 3. Install pip into the venv's site-packages with the base interpreter.
    let mut command = hidden_command(base);
    command
        .args(["-m", "pip", "install", "--upgrade", "--target"])
        .arg(venv_site_packages(runtime_dir))
        .arg("pip");
    run_step(causes, "pip install --target", command);
    if pip_importable(&venv_python) {
        return true;
    }

    // 4. Last resort: official get-pip.py, run by the venv interpreter, then deleted.
    let script = env::temp_dir().join(format!("get-pip-{}.py", unique_suffix()));
    let mut download = hidden_command(if cfg!(windows) { "curl.exe" } else { "curl" });
    download
        .args(["-fsSL", "--output"])
        .arg(&script)
        .arg(get_pip_url);
    if run_step(causes, "descarga de get-pip.py", download) {
        let mut command = hidden_command(&venv_python);
        command.arg(&script);
        run_step(causes, "get-pip.py", command);
    }
    let _ = fs::remove_file(&script);

    // 5. Final proof: pip must import in the venv.
    let mut check = hidden_command(&venv_python);
    check.args(["-c", "import pip"]);
    run_step(causes, "import pip", check)
}

/// Whether `import pip` succeeds silently in `python`.
fn pip_importable(python: &Path) -> bool {
    python_check(python, "import pip", &[], &[])
}

/// Records a failed attempt in `causes` with the last non-empty stderr line. Returns whether the
/// attempt succeeded.
fn run_step(causes: &mut Vec<String>, step: &str, mut command: Command) -> bool {
    match command.stdin(Stdio::null()).output() {
        Ok(output) if output.status.success() => true,
        Ok(output) => {
            let line = last_stderr_line(&output.stderr, output.status);
            causes.push(format!("{step}: {line}"));
            false
        }
        Err(error) => {
            causes.push(format!("{step}: no se pudo ejecutar ({error})"));
            false
        }
    }
}

/// Last non-empty stderr line, or the exit status when stderr is silent.
fn last_stderr_line(stderr: &[u8], status: ExitStatus) -> String {
    String::from_utf8_lossy(stderr)
        .lines()
        .map(str::trim)
        .rfind(|line| !line.is_empty())
        .map_or_else(|| format!("terminó con {status}"), str::to_string)
}

/// The venv's `site-packages`: `Lib\site-packages` on Windows, `lib/python3.*/site-packages` elsewhere.
fn venv_site_packages(runtime_dir: &Path) -> PathBuf {
    if cfg!(windows) {
        return runtime_dir.join("Lib").join("site-packages");
    }
    let lib = runtime_dir.join("lib");
    let python_dir = fs::read_dir(&lib).ok().and_then(|entries| {
        entries
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .find(|path| {
                path.file_name()
                    .and_then(OsStr::to_str)
                    .is_some_and(|name| name.starts_with("python3"))
            })
    });
    python_dir
        .unwrap_or_else(|| lib.join("python3"))
        .join("site-packages")
}

/// Pinned sherpa-onnx wheel for Qwen3-ASR (latest release shipping Windows x64 wheels).
pub const SHERPA_ONNX_PACKAGE: &str = "sherpa-onnx==2.0.4";

/// Packages the selected engine needs, plus `librosa` for speaker markers. The other engine's
/// package is left out, and `soundcard` is added only on Windows.
pub fn packages_for_engine(engine: &str, speaker_markers: bool, windows: bool) -> Vec<&'static str> {
    let mut packages = vec!["numpy>=2.0,<3", "python-dotenv>=1.0,<2", "sounddevice==0.5.3"];
    if windows {
        packages.push("soundcard==0.4.6");
    }
    match engine {
        "whistle" => packages.push("cactus-needle==3.1.0"),
        "whisper" => packages.push("faster-whisper==1.2.1"),
        "qwen3_asr" => packages.push(SHERPA_ONNX_PACKAGE),
        _ => {}
    }
    if speaker_markers {
        packages.push("librosa==0.11.0");
    }
    packages
}

/// Installs `packages` with `uv` when it is found, otherwise with the venv's pip.
fn install_packages(app: &AppHandle, paths: &SttPaths, packages: &[&str]) -> Result<(), String> {
    let command = match find_uv() {
        Some(uv) => {
            let mut command = hidden_command(uv);
            command
                .args(["pip", "install", "--python"])
                .arg(&paths.python_exe)
                .args(packages);
            command
        }
        None => {
            let mut command = hidden_command(&paths.python_exe);
            command
                .args([
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "--progress-bar",
                    "off",
                ])
                .args(packages);
            command
        }
    };
    run_streaming(
        app,
        command,
        "requirements",
        Some(25.0),
        "La instalación de dependencias",
    )
}

/// Locates `uv` on PATH or in the usual install folders.
fn find_uv() -> Option<PathBuf> {
    let name = if cfg!(windows) { "uv.exe" } else { "uv" };
    let mut candidates: Vec<PathBuf> = env::var_os("PATH")
        .map(|path| env::split_paths(&path).map(|dir| dir.join(name)).collect())
        .unwrap_or_default();
    if let Some(home) = env::var_os("HOME") {
        candidates.push(PathBuf::from(home).join(".local/bin").join(name));
    }
    candidates.push(Path::new("/opt/homebrew/bin").join(name));
    candidates.push(Path::new("/usr/local/bin").join(name));
    candidates.into_iter().find(|candidate| candidate.is_file())
}

async fn install_whistle(app: &AppHandle, paths: &SttPaths) -> Result<(), String> {
    let models_dir = paths.models_dir.clone();
    let present = blocking(move || Ok(whistle_model_sha(&models_dir).is_some_and(|sha| sha.eq_ignore_ascii_case(WHISTLE_SHA256)))).await?;
    if !present {
        download_whistle(app, &paths.models_dir).await?;
    }

    emit_progress(
        app,
        "needle_engine",
        "Preparando el motor local de Whistle…",
        Some(88.0),
    );
    let python = paths.python_exe.clone();
    let weights = paths.models_dir.join(WHISTLE_FILE);
    let app = app.clone();
    blocking(move || prepare_needle_engine(&app, &python, &weights)).await
}

/// Makes the Needle 3 engine available and proves Whistle loads with the downloaded weights.
///
/// The `needle fetch` CLI is deliberately avoided: it downloads every pinned generation wheel and
/// fails with a 404 when one of them is unpublished, even though Whistle itself is installable.
fn prepare_needle_engine(app: &AppHandle, python: &Path, weights: &Path) -> Result<(), String> {
    let prepared = run_streaming(
        app,
        needle_python(python, NEEDLE_ENGINE_PREPARE),
        "needle_engine",
        Some(88.0),
        "Motor de Whistle",
    );

    let mut load = needle_python(python, NEEDLE_WHISTLE_LOAD);
    load.arg(weights);
    match run_streaming(app, load, "needle_verify", Some(94.0), "Verificación de Whistle") {
        Ok(()) => Ok(()),
        Err(load_error) => Err(match prepared {
            Ok(()) => load_error,
            Err(prepare_error) => format!("{prepare_error}. {load_error}"),
        }),
    }
}

/// Hidden, unbuffered Python invocation carrying the telemetry opt-outs the engine expects.
fn needle_python(python: &Path, code: &str) -> Command {
    let mut command = hidden_command(python);
    command
        .arg("-c")
        .arg(code)
        .env("NEEDLE_TELEMETRY", "0")
        .env("DO_NOT_TRACK", "1")
        .env("PYTHONUNBUFFERED", "1");
    command
}

/// Whether the Needle 3 engine library is already present for the selected interpreter.
fn needle_engine_ready(python: &Path) -> bool {
    python_check(
        python,
        NEEDLE_ENGINE_READY,
        &[],
        &[("NEEDLE_TELEMETRY", "0"), ("DO_NOT_TRACK", "1")],
    )
}

/// Downloads every Qwen3-ASR bundle file that is missing or fails its pinned SHA-256, one file at
/// a time. Each file is verified before it is renamed into place.
async fn install_qwen3_asr(app: &AppHandle, paths: &SttPaths) -> Result<(), String> {
    let models_dir = paths.models_dir.clone();
    let pending = blocking(move || Ok(qwen3_asr_pending(&models_dir))).await?;
    let bundle = paths.models_dir.join(QWEN3_ASR_DIR);
    for (rel, sha) in pending {
        let url = format!("https://huggingface.co/{QWEN3_ASR_REPO}/resolve/{QWEN3_ASR_REVISION}/{rel}");
        emit_progress(
            app,
            "qwen3_asr_download",
            &format!("Descargando Qwen3-ASR: {rel}…"),
            Some(60.0),
        );
        download_verified(&url, &bundle.join(rel), sha).await?;
    }
    Ok(())
}

/// Streams `url` to a temporary file beside `dest`, checks its size and SHA-256 against the pin,
/// then renames it into place. The temporary file is removed on any failure.
async fn download_verified(url: &str, dest: &Path, sha256: &str) -> Result<(), String> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(io_error)?;
    let name = dest.file_name().and_then(OsStr::to_str).unwrap_or("model");
    let temp = parent.join(format!("{name}.{}.download", unique_suffix()));
    let result = fetch_verified(url, &temp, sha256)
        .await
        .and_then(|()| fs::rename(&temp, dest).map_err(io_error));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

async fn fetch_verified(url: &str, dest: &Path, sha256: &str) -> Result<(), String> {
    let mut response = reqwest::get(url)
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|e| format!("No se pudo descargar {url}: {e}"))?;
    let expected_len = response.content_length();
    let mut file = File::create(dest).map_err(io_error)?;
    let mut hasher = Sha256::new();
    let mut received: u64 = 0;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| format!("Descarga interrumpida ({url}): {e}"))?
    {
        hasher.update(&chunk);
        file.write_all(&chunk).map_err(io_error)?;
        received += chunk.len() as u64;
    }
    file.flush().map_err(io_error)?;
    drop(file);

    if expected_len.is_some_and(|len| len != received) {
        return Err(format!("Descarga incompleta de {url}: {received} bytes."));
    }
    let actual = to_hex(&hasher.finalize());
    if !actual.eq_ignore_ascii_case(sha256) {
        return Err(format!("La verificación SHA-256 de {url} falló (obtenido {actual})."));
    }
    Ok(())
}

async fn install_whisper(app: &AppHandle, paths: &SttPaths, size: WhisperSize) -> Result<(), String> {
    let label = whisper_size_name(size);
    emit_progress(
        app,
        "whisper_prefetch",
        &format!("Descargando Whisper {label}…"),
        Some(55.0),
    );
    let python = paths.python_exe.clone();
    let app = app.clone();
    blocking(move || {
        let mut command = hidden_command(&python);
        command
            .arg("-c")
            .arg(WHISPER_PREFETCH)
            .arg(label)
            .env_remove("HF_HUB_OFFLINE")
            .env("PYTHONUNBUFFERED", "1");
        run_streaming(&app, command, "whisper_prefetch", Some(55.0), "La descarga de Whisper")
    })
    .await
}

/// Downloads `whistle.cact` to a temporary file, verifies its SHA-256, then renames it into place.
async fn download_whistle(app: &AppHandle, models_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(models_dir).map_err(io_error)?;
    let temp = models_dir.join(format!("{WHISTLE_FILE}.{}.download", unique_suffix()));
    let result = fetch_whistle_to(app, &temp)
        .await
        .and_then(|()| fs::rename(&temp, models_dir.join(WHISTLE_FILE)).map_err(io_error));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

async fn fetch_whistle_to(app: &AppHandle, dest: &Path) -> Result<(), String> {
    let mut response = reqwest::get(WHISTLE_URL)
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|e| format!("No se pudo descargar Cactus Whistle: {e}"))?;
    let total = response.content_length().filter(|total| *total > 0);
    let mut file = File::create(dest).map_err(io_error)?;
    let mut hasher = Sha256::new();
    let mut received: u64 = 0;
    let mut last_reported: Option<u64> = None;

    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| format!("Descarga de Cactus Whistle interrumpida: {e}"))?
    {
        hasher.update(&chunk);
        file.write_all(&chunk).map_err(io_error)?;
        received += chunk.len() as u64;
        if let Some(total) = total {
            let whole = (received.saturating_mul(100) / total).min(100);
            if last_reported != Some(whole) {
                last_reported = Some(whole);
                emit_progress(
                    app,
                    "whistle_download",
                    "Descargando Cactus Whistle…",
                    Some(map_download_percent(whole)),
                );
            }
        }
    }
    file.flush().map_err(io_error)?;
    drop(file);

    let actual = to_hex(&hasher.finalize());
    if !actual.eq_ignore_ascii_case(WHISTLE_SHA256) {
        return Err(format!(
            "La verificación SHA-256 de {WHISTLE_FILE} falló (obtenido {actual})."
        ));
    }
    Ok(())
}

pub(crate) fn run_checked(mut command: Command, label: &str) -> Result<(), String> {
    let output = command
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("{label} no pudo ejecutarse: {e}"))?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "{label} falló ({}): {}",
        output.status,
        stderr_tail(&output.stderr)
    ))
}

/// Maps whistle download progress (0..=100 percent of bytes) into the 50..=85 band of the overall
/// install progress.
fn map_download_percent(percent: u64) -> f64 {
    50.0 + (percent.min(100) as f64) * 35.0 / 100.0
}

/// Runs `command` and forwards each output line to the `phase` progress event as
/// `"<prefix>: <line>"`. Fails with the last few output lines.
fn run_streaming(
    app: &AppHandle,
    command: Command,
    phase: &'static str,
    percent: Option<f64>,
    prefix: &str,
) -> Result<(), String> {
    let mut throttle = ProgressThrottle::new(PROGRESS_INTERVAL);
    let result = stream_command(command, prefix, |message| {
        if let Some(message) = throttle.offer(message) {
            emit_progress(app, phase, &message, percent);
        }
    });
    if let Some(message) = throttle.take_pending() {
        emit_progress(app, phase, &message, percent);
    }
    result
}

/// Spawns `command` with piped output and passes each non-blank line to `on_line` as it arrives.
/// Reader threads drain both pipes so the child never blocks on a full buffer.
fn stream_command(
    mut command: Command,
    prefix: &str,
    mut on_line: impl FnMut(String),
) -> Result<(), String> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{prefix} no pudo ejecutarse: {e}"))?;

    let (sender, lines) = mpsc::channel::<String>();
    let mut readers = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        readers.push(spawn_line_reader(stdout, sender.clone()));
    }
    if let Some(stderr) = child.stderr.take() {
        readers.push(spawn_line_reader(stderr, sender.clone()));
    }
    drop(sender);

    let mut tail: VecDeque<String> = VecDeque::with_capacity(FAILURE_TAIL_LINES);
    for raw in lines {
        let Some(line) = progress_line(&raw) else {
            continue;
        };
        if tail.len() == FAILURE_TAIL_LINES {
            tail.pop_front();
        }
        tail.push_back(line.clone());
        on_line(format!("{prefix}: {line}"));
    }
    for reader in readers {
        let _ = reader.join();
    }

    let status = child
        .wait()
        .map_err(|e| format!("{prefix} no pudo completarse: {e}"))?;
    if status.success() {
        return Ok(());
    }
    let tail = Vec::from(tail);
    Err(if tail.is_empty() {
        format!("{prefix} falló ({status})")
    } else {
        format!("{prefix} falló ({status}): {}", tail.join(" | "))
    })
}

/// Reads one pipe line by line (lossy UTF-8) on a background thread until it closes.
fn spawn_line_reader(pipe: impl Read + Send + 'static, sender: mpsc::Sender<String>) -> JoinHandle<()> {
    thread::spawn(move || {
        let mut reader = BufReader::new(pipe);
        let mut raw = Vec::new();
        loop {
            raw.clear();
            match reader.read_until(b'\n', &mut raw) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if sender.send(String::from_utf8_lossy(&raw).into_owned()).is_err() {
                        break;
                    }
                }
            }
        }
    })
}

/// Trims one output line for the UI, dropping blank lines and capping its length.
fn progress_line(raw: &str) -> Option<String> {
    let line = raw.trim();
    if line.is_empty() {
        return None;
    }
    if line.chars().count() <= PROGRESS_MAX_CHARS {
        return Some(line.to_string());
    }
    let mut shortened: String = line.chars().take(PROGRESS_MAX_CHARS - 1).collect();
    shortened.push('…');
    Some(shortened)
}

/// Lets one progress event through per interval. The newest suppressed line is kept, so the last
/// line of a burst still reaches the UI.
struct ProgressThrottle {
    interval: Duration,
    last_sent: Option<Instant>,
    pending: Option<String>,
}

impl ProgressThrottle {
    fn new(interval: Duration) -> Self {
        Self {
            interval,
            last_sent: None,
            pending: None,
        }
    }

    fn offer(&mut self, message: String) -> Option<String> {
        let now = Instant::now();
        if self
            .last_sent
            .is_none_or(|sent| now.duration_since(sent) >= self.interval)
        {
            self.last_sent = Some(now);
            self.pending = None;
            Some(message)
        } else {
            self.pending = Some(message);
            None
        }
    }

    fn take_pending(&mut self) -> Option<String> {
        self.pending.take()
    }
}

/// Last few non-empty stderr lines, enough to explain a failed install step.
fn stderr_tail(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let lines: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !is_decoration(line))
        .map(|line| line.chars().take(300).collect::<String>())
        .collect();
    lines[lines.len().saturating_sub(3)..].join(" | ")
}

/// Python 3.11+ underlines error spans with runs of `~` and `^`; those lines carry no information.
fn is_decoration(line: &str) -> bool {
    line.chars().all(|c| matches!(c, '~' | '^' | ' ' | '|'))
}

fn emit_progress(app: &AppHandle, phase: &'static str, message: &str, percent: Option<f64>) {
    let _ = app.emit(
        PROGRESS_EVENT,
        ProvisionProgress {
            phase,
            message: message.to_string(),
            percent,
        },
    );
}

/// Runs blocking work off the async runtime and flattens the join error into a message.
pub(crate) async fn blocking<T, F>(work: F) -> Result<T, String>
where
    F: FnOnce() -> Result<T, String> + Send + 'static,
    T: Send + 'static,
{
    tauri::async_runtime::spawn_blocking(work)
        .await
        .map_err(|e| e.to_string())?
}

pub(crate) fn unique_suffix() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or(0);
    format!("{}-{nanos}", std::process::id())
}

pub(crate) fn io_error(error: io::Error) -> String {
    format!("error de archivo: {error}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_devices_json_reads_both_lists_and_no_detail() {
        let devices = parse_devices_json(
            r#"{"microphones": ["Mic A", "Mic B"], "speakers": ["Speakers"]}"#,
        )
        .unwrap();

        assert_eq!(devices.microphones, vec!["Mic A", "Mic B"]);
        assert_eq!(devices.speakers, vec!["Speakers"]);
        assert_eq!(devices.detail, None);
    }

    #[test]
    fn parse_devices_json_keeps_the_error_as_detail() {
        let devices = parse_devices_json(
            r#"{"microphones": [], "speakers": [], "error": "soundcard missing"}"#,
        )
        .unwrap();

        assert!(devices.microphones.is_empty());
        assert!(devices.speakers.is_empty());
        assert_eq!(devices.detail.as_deref(), Some("soundcard missing"));
    }

    #[test]
    fn parse_devices_json_trims_names_and_drops_empty_ones() {
        let devices = parse_devices_json(
            r#"{"microphones": ["  Mic  ", "", "   "], "speakers": [" "], "error": "  "}"#,
        )
        .unwrap();

        assert_eq!(devices.microphones, vec!["Mic"]);
        assert!(devices.speakers.is_empty());
        assert_eq!(devices.detail, None, "a blank error is no error");
    }

    #[test]
    fn parse_devices_json_uses_only_the_last_non_empty_line() {
        let stdout = "SoundCard warning: something\n{\"microphones\": [\"Mic\"], \"speakers\": []}\n\n  \n";

        let devices = parse_devices_json(stdout).unwrap();

        assert_eq!(devices.microphones, vec!["Mic"]);
    }

    #[test]
    fn parse_devices_json_rejects_invalid_or_empty_output() {
        assert!(parse_devices_json("not json").is_none());
        assert!(parse_devices_json("{\"microphones\": [\"Mic\"]} trailing noise").is_none());
        assert!(parse_devices_json("").is_none());
        assert!(parse_devices_json("  \n \n").is_none());
    }

    #[test]
    fn device_listing_off_windows_is_empty_and_says_so() {
        let devices = non_windows_devices();

        assert!(devices.microphones.is_empty());
        assert!(devices.speakers.is_empty());
        assert_eq!(devices.detail.as_deref(), Some("Solo disponible en Windows."));
    }

    #[test]
    fn auto_selects_qwen3_on_windows_x64_whistle_on_macos_arm64_and_whisper_elsewhere() {
        assert_eq!(auto_engine("windows", "x86_64"), "qwen3_asr");
        assert_eq!(auto_engine("macos", "aarch64"), "whistle");
        assert_eq!(auto_engine("macos", "x86_64"), "whisper");
        assert_eq!(auto_engine("windows", "aarch64"), "whisper");
        assert_eq!(auto_engine("linux", "x86_64"), "whisper");
    }

    #[test]
    fn explicit_engine_choice_is_kept() {
        assert_eq!(resolve_effective_engine(SttEngine::Whisper), "whisper");
        assert_eq!(resolve_effective_engine(SttEngine::Whistle), "whistle");
        assert_eq!(resolve_effective_engine(SttEngine::Qwen3Asr), "qwen3_asr");
    }

    #[test]
    fn packages_for_qwen_pin_sherpa_onnx_and_skip_the_other_engines() {
        let packages = packages_for_engine("qwen3_asr", false, true);
        assert!(packages.contains(&SHERPA_ONNX_PACKAGE));
        assert!(packages.contains(&"sherpa-onnx==2.0.4"));
        assert!(packages.iter().all(|p| !p.starts_with("faster-whisper")));
        assert!(packages.iter().all(|p| !p.starts_with("cactus-needle")));
        assert!(packages.contains(&"soundcard==0.4.6"));
    }

    #[test]
    fn qwen_status_requires_every_file_and_a_working_sherpa_import() {
        let ready = qwen3_asr_status("m".into(), true, &[], true);
        assert!(ready.installed);
        assert_eq!(ready.engine, "qwen3_asr");
        assert_eq!(ready.model_label, "Qwen3-ASR 0.6B");

        let missing_file = qwen3_asr_status("m".into(), true, &["encoder.int8.onnx"], true);
        assert!(!missing_file.installed);
        assert!(missing_file.detail.contains("encoder.int8.onnx"));

        let no_sherpa = qwen3_asr_status("m".into(), true, &[], false);
        assert!(!no_sherpa.installed);
        assert!(no_sherpa.detail.contains("sherpa-onnx"));

        let no_python = qwen3_asr_status("m".into(), false, &[], false);
        assert!(!no_python.installed);
        assert!(!no_python.python_ready);
    }

    #[test]
    fn qwen_pending_lists_every_file_when_the_bundle_is_absent() {
        let scratch = tempfile::tempdir().unwrap();
        let pending = qwen3_asr_pending(scratch.path());
        assert_eq!(pending.len(), QWEN3_ASR_FILES.len());
        assert!(pending.iter().any(|(rel, _)| *rel == "tokenizer/merges.txt"));
    }

    #[test]
    fn qwen_bundle_pins_six_files_with_full_sha256() {
        assert_eq!(QWEN3_ASR_FILES.len(), 6);
        for (rel, sha) in QWEN3_ASR_FILES {
            assert_eq!(sha.len(), 64, "{rel}");
            assert!(sha.chars().all(|c| c.is_ascii_hexdigit()), "{rel}");
        }
    }

    #[test]
    fn whistle_status_needs_only_matching_model_and_needle() {
        let ready = whistle_status("m".into(), true, Some(WHISTLE_SHA256), true);
        assert!(ready.installed);
        assert_eq!(ready.engine, "whistle");
        assert_eq!(ready.model_label, "Cactus Whistle");

        let upper = WHISTLE_SHA256.to_uppercase();
        assert!(whistle_status("m".into(), true, Some(upper.as_str()), true).installed);

        assert!(!whistle_status("m".into(), true, Some("deadbeef"), true).installed);
        assert!(!whistle_status("m".into(), true, None, true).installed);
        assert!(!whistle_status("m".into(), true, Some(WHISTLE_SHA256), false).installed);
        let no_python = whistle_status("m".into(), false, Some(WHISTLE_SHA256), false);
        assert!(!no_python.installed);
        assert!(!no_python.python_ready);
    }

    #[test]
    fn whisper_status_checks_only_the_selected_size_cache() {
        let cached = whisper_status("m".into(), true, WhisperSize::Medium, true);
        assert!(cached.installed);
        assert_eq!(cached.engine, "whisper");
        assert_eq!(cached.model_label, "faster-whisper medium");
        assert_eq!(cached.detail, "Whisper medium listo.");

        let missing = whisper_status("m".into(), true, WhisperSize::Tiny, false);
        assert!(!missing.installed);
        assert!(missing.detail.contains("tiny"));
        assert!(!whisper_status("m".into(), false, WhisperSize::Tiny, true).installed);
    }

    fn paths_with(runtime_dir: &Path, python_exe: PathBuf) -> SttPaths {
        SttPaths {
            script_dir: runtime_dir.to_path_buf(),
            python_exe,
            models_dir: runtime_dir.join(MODELS_DIR),
            runtime_dir: runtime_dir.to_path_buf(),
        }
    }

    #[test]
    fn probe_status_reports_a_missing_python_without_running_one() {
        let scratch = tempfile::tempdir().unwrap();
        let runtime_dir = scratch.path().join(RUNTIME_DIR);
        let paths = paths_with(&runtime_dir, runtime_dir.join(python_relative()));
        let settings = AppSettings {
            stt_engine: SttEngine::Whisper,
            whisper_model: WhisperSize::Tiny,
            ..AppSettings::default()
        };

        let status = probe_status(&paths, &settings);

        assert!(!status.installed);
        assert!(!status.python_ready);
        assert_eq!(status.detail, "Falta el entorno Python del motor STT.");
    }

    #[test]
    fn managed_runtime_is_identified_by_its_folder() {
        let runtime_dir = PathBuf::from("/data/python-runtime");
        let managed = paths_with(&runtime_dir, runtime_dir.join("bin/python"));
        assert!(is_managed_runtime(&managed));

        let dev = paths_with(&runtime_dir, PathBuf::from("/dev/venv/bin/python"));
        assert!(!is_managed_runtime(&dev));
        assert!(!incompatible_managed_runtime(&dev));
    }

    #[test]
    fn incompatible_managed_runtime_is_flagged_and_not_reported_ready() {
        let scratch = tempfile::tempdir().unwrap();
        let runtime_dir = scratch.path().join(RUNTIME_DIR);
        let python_exe = runtime_dir.join(python_relative());
        fs::create_dir_all(python_exe.parent().unwrap()).unwrap();
        fs::write(&python_exe, "not an interpreter").unwrap();
        let paths = paths_with(&runtime_dir, python_exe);
        let settings = AppSettings {
            stt_engine: SttEngine::Whisper,
            ..AppSettings::default()
        };

        assert!(incompatible_managed_runtime(&paths));
        let status = probe_status(&paths, &settings);

        assert!(!status.installed);
        assert!(!status.python_ready);
        assert_eq!(status.detail, INCOMPATIBLE_RUNTIME_DETAIL);
    }

    #[test]
    fn packages_for_whistle_install_needle_but_not_faster_whisper() {
        assert_eq!(
            packages_for_engine("whistle", false, false),
            vec![
                "numpy>=2.0,<3",
                "python-dotenv>=1.0,<2",
                "sounddevice==0.5.3",
                "cactus-needle==3.1.0",
            ]
        );
    }

    #[test]
    fn packages_for_whisper_install_faster_whisper_but_not_needle() {
        assert_eq!(
            packages_for_engine("whisper", false, false),
            vec![
                "numpy>=2.0,<3",
                "python-dotenv>=1.0,<2",
                "sounddevice==0.5.3",
                "faster-whisper==1.2.1",
            ]
        );
    }

    #[test]
    fn needle_engine_setup_never_calls_the_broken_cli() {
        for snippet in [NEEDLE_ENGINE_PREPARE, NEEDLE_ENGINE_READY, NEEDLE_WHISTLE_LOAD] {
            assert!(!snippet.contains("subprocess"), "no subprocess in the engine snippets");
            assert!(!snippet.contains("needle fetch"), "the needle fetch CLI must not be used");
        }
        let prepare = NEEDLE_ENGINE_PREPARE;
        let copy_at = prepare.find("shutil.copy2").expect("local reuse is part of the setup");
        let fetch_at = prepare.find("fetch.fetch_library").expect("hub fallback stays available");
        assert!(copy_at < fetch_at, "a local engine library is reused before downloading");
    }

    #[test]
    fn error_tail_drops_python_decoration_lines() {
        let bytes = b"Traceback (most recent call last):\n  File \"x.py\", line 1\n    raise X\n~~~~~~~^^^^\nValueError: boom\n";
        let tail = stderr_tail(bytes);
        assert!(tail.contains("ValueError: boom"), "{tail}");
        assert!(!tail.contains("~~~"), "{tail}");
    }

    #[test]
    fn packages_add_librosa_only_for_speaker_markers() {
        let markers = packages_for_engine("whistle", true, false);
        assert_eq!(markers.last(), Some(&"librosa==0.11.0"));
        assert!(!packages_for_engine("whistle", false, false).contains(&"librosa==0.11.0"));
    }

    #[test]
    fn packages_add_soundcard_only_on_windows() {
        let windows = packages_for_engine("whisper", false, true);
        assert_eq!(
            windows,
            vec![
                "numpy>=2.0,<3",
                "python-dotenv>=1.0,<2",
                "sounddevice==0.5.3",
                "soundcard==0.4.6",
                "faster-whisper==1.2.1",
            ]
        );
        assert!(!packages_for_engine("whisper", false, false).contains(&"soundcard==0.4.6"));
    }

    #[test]
    fn download_percent_maps_into_the_whistle_download_band() {
        assert_eq!(map_download_percent(0), 50.0);
        assert_eq!(map_download_percent(50), 67.5);
        assert_eq!(map_download_percent(100), 85.0);
        assert_eq!(map_download_percent(250), 85.0);
    }

    #[test]
    fn progress_lines_are_trimmed_capped_and_blank_lines_dropped() {
        assert_eq!(
            progress_line("  Collecting numpy \r\n"),
            Some("Collecting numpy".to_string())
        );
        assert_eq!(progress_line(" \t \n"), None);

        let capped = progress_line(&"x".repeat(400)).unwrap();
        assert_eq!(capped.chars().count(), PROGRESS_MAX_CHARS);
        assert!(capped.ends_with('…'));
    }

    #[test]
    fn progress_throttle_sends_first_line_then_only_the_newest_pending_one() {
        let mut throttle = ProgressThrottle::new(Duration::from_secs(60));
        assert_eq!(throttle.offer("a".into()), Some("a".into()));
        assert_eq!(throttle.offer("b".into()), None);
        assert_eq!(throttle.offer("c".into()), None);
        assert_eq!(throttle.take_pending(), Some("c".into()));
        assert_eq!(throttle.take_pending(), None);
    }

    #[cfg(unix)]
    #[test]
    fn run_streaming_forwards_stdout_and_stderr_with_the_prefix() {
        let mut command = Command::new("sh");
        command.args(["-c", "echo first; echo second >&2"]);
        let mut messages = Vec::new();

        let result = stream_command(command, "Prueba", |message| messages.push(message));

        assert!(result.is_ok());
        assert!(messages.contains(&"Prueba: first".to_string()));
        assert!(messages.contains(&"Prueba: second".to_string()));
    }

    #[cfg(unix)]
    #[test]
    fn run_streaming_always_flushes_the_final_line() {
        let mut command = Command::new("sh");
        command.args(["-c", r"printf 'a\nb'"]);
        let mut messages = Vec::new();

        stream_command(command, "Prueba", |message| messages.push(message)).unwrap();

        assert_eq!(messages.last().map(String::as_str), Some("Prueba: b"));
    }

    #[cfg(unix)]
    #[test]
    fn run_streaming_failure_quotes_only_the_last_five_lines() {
        let mut command = Command::new("sh");
        command.args(["-c", "for i in 1 2 3 4 5 6 7; do echo line$i; done; exit 3"]);

        let error = stream_command(command, "Instalando", |_| {}).unwrap_err();

        assert!(error.starts_with("Instalando falló ("), "{error}");
        assert!(error.contains("exit status: 3"), "{error}");
        assert!(error.ends_with("line3 | line4 | line5 | line6 | line7"), "{error}");
        assert!(!error.contains("line2"), "{error}");
    }

    #[test]
    fn run_streaming_reports_a_program_that_cannot_start() {
        let command = Command::new("meeting-transcriber-missing-program-for-tests");

        let error = stream_command(command, "Prueba", |_| {}).unwrap_err();

        assert!(error.starts_with("Prueba no pudo ejecutarse"), "{error}");
    }

    /// Missing on purpose: `file://` fails locally, so the last-resort download never uses network.
    #[cfg(unix)]
    const MISSING_GET_PIP_URL: &str = "file:///meeting-transcriber-test/missing-get-pip.py";

    /// Writes a fake `python3` shell script that logs each call to `log`. Its `-m venv` creates the
    /// venv folder and then fails like a broken `ensurepip`. The venv interpreter is a symlink to the
    /// same script, so `ensurepip` and `import pip` either succeed or fail as the test needs.
    #[cfg(unix)]
    fn fake_base_interpreter(dir: &Path, log: &Path, ensurepip_works: bool) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;

        let marker = dir.join("pip-ready");
        let ensurepip = if ensurepip_works {
            format!("  touch '{}'\n  exit 0\n", marker.display())
        } else {
            "  echo 'ensurepip: Access is denied' >&2\n  exit 1\n".to_string()
        };
        let script = format!(
            "#!/bin/sh\n\
             echo \"$*\" >> '{log}'\n\
             if [ \"$1\" = \"-c\" ]; then\n\
               if [ -f '{marker}' ]; then exit 0; fi\n\
               echo \"No module named 'pip'\" >&2\n\
               exit 1\n\
             fi\n\
             if [ \"$1\" = \"-m\" ] && [ \"$2\" = \"venv\" ]; then\n\
               if [ \"$3\" = \"--without-pip\" ]; then\n\
                 mkdir -p \"$4/bin\" \"$4/lib/python3.12/site-packages\" && ln -sf \"$0\" \"$4/bin/python\" && exit 0\n\
                 exit 1\n\
               fi\n\
               mkdir -p \"$3/bin\" && ln -sf \"$0\" \"$3/bin/python\"\n\
               echo 'ensurepip: Access is denied' >&2\n\
               exit 1\n\
             fi\n\
             if [ \"$1\" = \"-m\" ] && [ \"$2\" = \"ensurepip\" ]; then\n\
             {ensurepip}\
             fi\n\
             echo \"pip: No module named pip\" >&2\n\
             exit 1\n",
            log = log.display(),
            marker = marker.display(),
            ensurepip = ensurepip,
        );
        let path = dir.join("python3");
        fs::write(&path, script).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[cfg(unix)]
    #[test]
    fn venv_chain_retries_without_pip_then_reports_the_base_interpreter_when_everything_fails() {
        let scratch = tempfile::tempdir().unwrap();
        let log = scratch.path().join("calls.log");
        let base = fake_base_interpreter(scratch.path(), &log, false);
        let runtime_dir = scratch.path().join(RUNTIME_DIR);

        let error = provision_venv(&base, &runtime_dir, MISSING_GET_PIP_URL).unwrap_err();

        let calls = fs::read_to_string(&log).unwrap();
        let runtime = runtime_dir.display().to_string();
        assert!(calls.contains(&format!("-m venv {runtime}\n")), "{calls}");
        assert!(
            calls.contains(&format!("-m venv --without-pip {runtime}\n")),
            "{calls}"
        );
        assert!(error.contains(&base.display().to_string()), "{error}");
        assert!(error.contains(&runtime), "{error}");
        assert!(error.contains("ensurepip: Access is denied"), "{error}");
        assert!(!runtime_dir.exists(), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn venv_chain_keeps_the_single_venv_call_when_pip_already_imports() {
        use std::os::unix::fs::PermissionsExt;

        let scratch = tempfile::tempdir().unwrap();
        let log = scratch.path().join("calls.log");
        let script = format!(
            "#!/bin/sh\n\
             echo \"$*\" >> '{log}'\n\
             if [ \"$1\" = \"-c\" ]; then exit 0; fi\n\
             if [ \"$1\" = \"-m\" ] && [ \"$2\" = \"venv\" ]; then\n\
               mkdir -p \"$3/bin\" && ln -sf \"$0\" \"$3/bin/python\" && exit 0\n\
             fi\n\
             exit 1\n",
            log = log.display(),
        );
        let base = scratch.path().join("python3");
        fs::write(&base, script).unwrap();
        fs::set_permissions(&base, fs::Permissions::from_mode(0o755)).unwrap();
        let runtime_dir = scratch.path().join(RUNTIME_DIR);

        provision_venv(&base, &runtime_dir, MISSING_GET_PIP_URL).unwrap();

        let calls = fs::read_to_string(&log).unwrap();
        assert_eq!(
            calls,
            format!("-m venv {}\n-c import pip\n", runtime_dir.display()),
        );
    }

    #[cfg(unix)]
    #[test]
    fn venv_chain_succeeds_through_ensurepip_after_the_without_pip_retry() {
        let scratch = tempfile::tempdir().unwrap();
        let log = scratch.path().join("calls.log");
        let base = fake_base_interpreter(scratch.path(), &log, true);
        let runtime_dir = scratch.path().join(RUNTIME_DIR);

        provision_venv(&base, &runtime_dir, MISSING_GET_PIP_URL).unwrap();

        let calls = fs::read_to_string(&log).unwrap();
        let runtime = runtime_dir.display().to_string();
        assert!(
            calls.contains(&format!("-m venv --without-pip {runtime}\n")),
            "{calls}"
        );
        assert!(
            calls.contains("-m ensurepip --upgrade --default-pip\n"),
            "{calls}"
        );
        assert!(!calls.contains("pip install"), "{calls}");
        assert!(runtime_dir.join(python_relative()).is_file());
    }
}

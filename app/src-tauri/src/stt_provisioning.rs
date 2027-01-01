//! Speech-to-text provisioning for the native `mt-stt-worker`: engine resolution (same rules as
//! `crates/mt-stt/src/engine.rs`), the worker binary and model locations, the status of the
//! selected engine, and an install flow that downloads only that engine's pinned model files.
//! No Python, virtualenv or pip is involved.

use std::env;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::read::GzDecoder;
use mt_core::{AppSettings, SttEngine, WhisperSize};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter, Manager};

use crate::settings_store::Platform;

/// Env var that points at a specific `mt-stt-worker` binary.
pub const WORKER_OVERRIDE_ENV: &str = "MT_STT_WORKER";
/// File name of the native worker (the Tauri sidecar), without the platform extension.
pub const WORKER_NAME: &str = "mt-stt-worker";
/// Flag that makes the worker print the Windows audio devices as one JSON line.
pub const LIST_DEVICES_FLAG: &str = "--list-devices";
/// Workspace root of this checkout, for the development fallback `<repo>/target/<profile>/`.
const WORKSPACE_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
/// Cargo profiles searched, in order, by the development fallback.
const DEV_PROFILES: [&str; 2] = ["debug", "release"];
/// File that marks a development checkout of this repository.
const DEV_MARKER: &str = "crates/mt-stt/Cargo.toml";
/// Models folder of a development checkout, used when it already holds an engine bundle.
const DEV_MODELS_DIR: &str = "models";
/// Models folder under the app local data directory; `MT_MODELS_DIR` for the worker.
const MODELS_DIR: &str = "stt-models";
const PROGRESS_EVENT: &str = "stt-provision-progress";
/// Shown for the device list off Windows, where WASAPI devices do not exist.
const NOT_WINDOWS_DETAIL: &str = "Solo disponible en Windows.";
/// Shown when the worker prints nothing usable and writes nothing to stderr.
const DEVICE_OUTPUT_INVALID_DETAIL: &str = "mt-stt-worker no devolvió una lista de dispositivos válida.";
/// Progress band used by the downloads, in percent of the whole install.
const DOWNLOAD_BAND: (f64, f64) = (10.0, 90.0);

/// Engine identifiers, as sent in `TRANSCRIPTION_ENGINE` and reported in [`SttModelStatus`].
pub mod engine_id {
    pub const QWEN3_ASR: &str = "qwen3_asr";
    pub const TINYASR: &str = "tinyasr";
    pub const WHISPER: &str = "whisper";
}

/// Local STT engines the native worker can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineKind {
    Qwen3Asr,
    TinyAsr,
    Whisper,
}

impl EngineKind {
    /// Identifier reported to the UI.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Qwen3Asr => engine_id::QWEN3_ASR,
            Self::TinyAsr => engine_id::TINYASR,
            Self::Whisper => engine_id::WHISPER,
        }
    }
}

/// One pinned model file. The installed path is `<models>/<bundle dir>/<rel>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedFile {
    /// Installed path, relative to the bundle folder.
    pub rel: &'static str,
    /// Path of the downloaded artifact in the Hugging Face repository.
    pub remote: &'static str,
    /// SHA-256 of the downloaded artifact (the `.gz` itself for compressed files).
    pub sha256: &'static str,
    /// Exact size of the installed file, when pinned.
    pub size: Option<u64>,
    /// Whether the artifact is gzip-compressed and installed decompressed.
    pub gzip: bool,
}

impl PinnedFile {
    const fn plain(rel: &'static str, sha256: &'static str, size: Option<u64>) -> Self {
        Self { rel, remote: rel, sha256, size, gzip: false }
    }

    const fn gzip(rel: &'static str, remote: &'static str, sha256: &'static str, size: u64) -> Self {
        Self { rel, remote, sha256, size: Some(size), gzip: true }
    }
}

/// Pinned files of one engine, downloaded from one Hugging Face repository revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelBundle {
    pub engine: EngineKind,
    pub label: &'static str,
    /// Folder under the models directory; must match `crates/mt-stt`.
    pub dir: &'static str,
    pub repo: &'static str,
    pub revision: &'static str,
    pub files: &'static [PinnedFile],
}

impl ModelBundle {
    /// Pinned download URL of `file`.
    pub fn url(&self, file: &PinnedFile) -> String {
        format!("https://huggingface.co/{}/resolve/{}/{}", self.repo, self.revision, file.remote)
    }
}

/// Qwen3-ASR 0.6B int8 bundle for sherpa-onnx (Windows x64 default).
pub const QWEN3_ASR_BUNDLE: ModelBundle = ModelBundle {
    engine: EngineKind::Qwen3Asr,
    label: "Qwen3-ASR 0.6B",
    dir: "qwen3-asr-0.6b",
    repo: "csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
    revision: "68818b2313fe77bd06f6a7c5068ff3ef59d02b8a",
    files: &[
        PinnedFile::plain("conv_frontend.onnx", "d22dc4423e0940e49884e903d2ea2f7e5567c14fc1aed97e4e26d6b8f208ef9e", None),
        PinnedFile::plain("encoder.int8.onnx", "60748d3e6744a57c9c91e1b17424a6c2990567e8adceb0783940c03ed98fa9d9", None),
        PinnedFile::plain("decoder.int8.onnx", "4f6885be5959ae26af3089d38ee7972c5fafbeeb1cf8d5e76eab6d8b61ca5771", None),
        PinnedFile::plain("tokenizer/vocab.json", "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", None),
        PinnedFile::plain("tokenizer/tokenizer_config.json", "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c", None),
        PinnedFile::plain("tokenizer/merges.txt", "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", None),
    ],
};

/// TinyASR `en-es-it-pt` pack plus its Silero VAD (macOS Apple Silicon default), gzip on the hub.
pub const TINYASR_BUNDLE: ModelBundle = ModelBundle {
    engine: EngineKind::TinyAsr,
    label: "TinyASR (español)",
    dir: "tinyasr",
    repo: "TelegramMessenger/TinyASR",
    revision: "688bb321efd4609a4ff1378647faba0a6ce4e48e",
    files: &[
        PinnedFile::gzip(
            "en-es-it-pt.tzf",
            "models/en-es-it-pt.tzf.gz",
            "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20",
            36_923_569,
        ),
        PinnedFile::gzip(
            "silero_vad.onnx",
            "models/silero_vad.onnx.gz",
            "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
            2_204_103,
        ),
    ],
};

/// Whisper small int8 for sherpa-onnx (universal fallback); the only pinned Whisper size.
pub const WHISPER_SMALL_BUNDLE: ModelBundle = ModelBundle {
    engine: EngineKind::Whisper,
    label: "Whisper small",
    dir: "whisper-small",
    repo: "csukuangfj/sherpa-onnx-whisper-small",
    revision: "8f3c18b358db4d1f2fc1eae49d75cd20989e4309",
    files: &[
        PinnedFile::plain(
            "small-encoder.int8.onnx",
            "4cbe7b22fa9026b843b60a68640c747de05bafb1a11b57edc0e66c232d9f33a9",
            Some(112_442_483),
        ),
        PinnedFile::plain(
            "small-decoder.int8.onnx",
            "acad50b5c782696e91b55914cc5ab4f756f1532f76e22aa6fc615f39fb69a8ee",
            Some(262_226_114),
        ),
        PinnedFile::plain(
            "small-tokens.txt",
            "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126",
            Some(816_730),
        ),
    ],
};

/// Every engine bundle the app can install.
pub const BUNDLES: [ModelBundle; 3] = [QWEN3_ASR_BUNDLE, TINYASR_BUNDLE, WHISPER_SMALL_BUNDLE];

/// Locations the STT engine needs, resolved once per call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SttPaths {
    /// Development checkout or app resources: the macOS audio helper lives below it.
    pub app_root: PathBuf,
    /// Folder holding the engine bundles; `MT_MODELS_DIR` for the worker.
    pub models_dir: PathBuf,
}

/// Status of the currently selected engine and model only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SttModelStatus {
    pub installed: bool,
    pub engine: &'static str,
    pub model_label: String,
    pub detail: String,
    pub models_dir: String,
}

/// Audio devices reported by `mt-stt-worker --list-devices`. `detail` explains an empty list.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WindowsAudioDevices {
    pub microphones: Vec<String>,
    pub speakers: Vec<String>,
    pub detail: Option<String>,
}

/// The `--list-devices` line printed by the worker.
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

/// Engine that runs for `engine` on `platform`. `auto` picks Qwen3-ASR on Windows x64, TinyASR
/// on macOS Apple Silicon and Whisper elsewhere (macOS Intel included), like `mt-stt`
/// `resolve_engine`. Qwen3-ASR is never the automatic choice on macOS. Pure.
pub fn resolve_engine(engine: SttEngine, platform: Platform) -> EngineKind {
    match engine {
        SttEngine::Qwen3Asr => EngineKind::Qwen3Asr,
        SttEngine::TinyAsr => EngineKind::TinyAsr,
        SttEngine::Whisper => EngineKind::Whisper,
        SttEngine::Auto if platform.auto_prefers_qwen3_asr() => EngineKind::Qwen3Asr,
        SttEngine::Auto if platform.tinyasr_supported() => EngineKind::TinyAsr,
        SttEngine::Auto => EngineKind::Whisper,
    }
}

/// Why `kind` cannot run on `platform` (the worker's messages), or `None` when it can. Pure.
pub fn unsupported_reason(kind: EngineKind, platform: Platform) -> Option<&'static str> {
    match kind {
        EngineKind::Qwen3Asr if !platform.qwen3_asr_supported() => {
            Some("Qwen3-ASR local está disponible en Windows x64 y macOS.")
        }
        EngineKind::TinyAsr if !platform.tinyasr_supported() => {
            Some("TinyASR local está disponible en Windows x64 y macOS Apple Silicon.")
        }
        _ => None,
    }
}

/// Pinned bundle of `kind`; Whisper has pinned files only for `small`. Pure.
pub fn bundle_for(kind: EngineKind, whisper_size: WhisperSize) -> Result<&'static ModelBundle, String> {
    match kind {
        EngineKind::Qwen3Asr => Ok(&QWEN3_ASR_BUNDLE),
        EngineKind::TinyAsr => Ok(&TINYASR_BUNDLE),
        EngineKind::Whisper if whisper_size == WhisperSize::Small => Ok(&WHISPER_SMALL_BUNDLE),
        EngineKind::Whisper => Err(format!(
            "Whisper {} no tiene archivos fijados; elige Whisper small.",
            whisper_size_name(whisper_size)
        )),
    }
}

/// Finds the models folder and the app root (development checkout or app resources).
pub fn resolve_stt_paths(app: &AppHandle) -> Result<SttPaths, String> {
    let cwd = env::current_dir().map_err(io_error)?;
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
    cwd.ancestors()
        .take(3)
        .find(|dir| dir.join(DEV_MARKER).is_file())
        .map(Path::to_path_buf)
}

/// A development checkout uses `<repo>/models` once it holds an engine bundle; otherwise models go
/// under the app local data directory.
fn layout(dev_root: Option<PathBuf>, resource_dir: PathBuf, data_dir: PathBuf) -> SttPaths {
    let dev_models = dev_root
        .as_deref()
        .map(|root| root.join(DEV_MODELS_DIR))
        .filter(|models| BUNDLES.iter().any(|bundle| models.join(bundle.dir).is_dir()));
    SttPaths {
        models_dir: dev_models.unwrap_or_else(|| data_dir.join(MODELS_DIR)),
        app_root: dev_root.unwrap_or(resource_dir),
    }
}

/// Worker file name on this platform (`mt-stt-worker.exe` on Windows).
fn worker_file_name() -> String {
    format!("{WORKER_NAME}{}", env::consts::EXE_SUFFIX)
}

/// Finds `mt-stt-worker`: the `MT_STT_WORKER` override (which must exist), else a sibling of the
/// app executable (the bundled sidecar), else `<workspace>/target/{debug,release}/`. Pure over
/// the filesystem.
pub fn find_worker_binary(
    override_path: Option<&Path>,
    current_exe: Option<&Path>,
    workspace_root: &Path,
) -> Result<PathBuf, String> {
    if let Some(path) = override_path {
        return if path.is_file() {
            Ok(path.to_path_buf())
        } else {
            Err(format!("{WORKER_OVERRIDE_ENV} apunta a {}, que no existe.", path.display()))
        };
    }
    let name = worker_file_name();
    let sibling = current_exe.and_then(Path::parent).map(|dir| dir.join(&name));
    let dev = DEV_PROFILES.iter().map(|profile| workspace_root.join("target").join(profile).join(&name));
    let candidates: Vec<PathBuf> = sibling.into_iter().chain(dev).collect();
    candidates.iter().find(|path| path.is_file()).cloned().ok_or_else(|| {
        let searched = candidates.iter().map(|path| path.display().to_string()).collect::<Vec<_>>();
        format!(
            "No se encontró el motor de transcripción nativo ({name}). Buscado en: {}. Compílalo con `cargo build -p mt-stt --bin {WORKER_NAME}` o define {WORKER_OVERRIDE_ENV}.",
            searched.join(", ")
        )
    })
}

/// [`find_worker_binary`] with the real environment, executable and workspace.
pub fn worker_binary() -> Result<PathBuf, String> {
    let override_path = env::var_os(WORKER_OVERRIDE_ENV)
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty());
    let current_exe = env::current_exe().ok();
    find_worker_binary(override_path.as_deref(), current_exe.as_deref(), Path::new(WORKSPACE_ROOT))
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

/// Stable label used in settings and the `WHISPER_MODEL` env var.
pub(crate) fn whisper_size_name(size: WhisperSize) -> &'static str {
    match size {
        WhisperSize::Tiny => "tiny",
        WhisperSize::Base => "base",
        WhisperSize::Small => "small",
        WhisperSize::Medium => "medium",
    }
}

/// Reports the status of the selected engine only, from its pinned files.
#[tauri::command]
pub async fn stt_model_status(
    app: AppHandle,
    settings: AppSettings,
) -> Result<SttModelStatus, String> {
    let paths = resolve_stt_paths(&app)?;
    blocking(move || Ok(probe_status(&paths.models_dir, &settings, Platform::current()))).await
}

/// Lists the WASAPI microphones and speakers through `mt-stt-worker --list-devices`. Never fails:
/// a missing worker, a failed run, or unreadable output gives empty lists with an explanation.
#[tauri::command]
pub async fn list_windows_audio_devices() -> Result<WindowsAudioDevices, String> {
    if !cfg!(windows) {
        return Ok(non_windows_devices());
    }
    let worker = match worker_binary() {
        Ok(worker) => worker,
        Err(detail) => return Ok(unavailable_devices(detail)),
    };
    blocking(move || Ok(query_windows_audio_devices(&worker))).await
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

/// Runs the worker's device listing and parses its JSON line. A non-zero exit or unreadable
/// output gives empty lists with the stderr tail as the detail.
fn query_windows_audio_devices(worker: &Path) -> WindowsAudioDevices {
    let mut command = hidden_command(worker);
    command.arg(LIST_DEVICES_FLAG).stdin(Stdio::null());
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

/// Downloads the pinned files of the selected engine that are missing or do not match, verifying
/// each one before it is moved into place, then re-checks the status.
#[tauri::command]
pub async fn install_selected_stt_model(
    app: AppHandle,
    settings: AppSettings,
) -> Result<SttModelStatus, String> {
    let paths = resolve_stt_paths(&app)?;
    let platform = Platform::current();
    let kind = resolve_engine(settings.stt_engine, platform);
    if let Some(reason) = unsupported_reason(kind, platform) {
        return Err(reason.to_string());
    }
    let bundle = bundle_for(kind, settings.whisper_model)?;

    let models_dir = paths.models_dir.clone();
    let pending = blocking(move || Ok(pending_files(bundle, &models_dir))).await?;
    let bundle_dir = paths.models_dir.join(bundle.dir);
    let total = pending.len();
    for (index, file) in pending.iter().enumerate() {
        let message = format!("Descargando {}: {}…", bundle.label, file.rel);
        let band = file_band(index, total);
        emit_progress(&app, "download", &message, Some(band.0));
        install_file(&app, bundle, file, &bundle_dir, &message, band).await?;
    }

    emit_progress(&app, "verify", "Verificando el motor seleccionado…", Some(95.0));
    let check_dir = paths.models_dir.clone();
    let status = blocking(move || Ok(probe_status(&check_dir, &settings, platform))).await?;
    if !status.installed {
        return Err(format!("El motor no quedó listo: {}", status.detail));
    }
    emit_progress(&app, "done", "Motor STT listo.", Some(100.0));
    Ok(status)
}

/// Downloads one pinned file to its place; gzip artifacts are verified, then decompressed.
async fn install_file(
    app: &AppHandle,
    bundle: &ModelBundle,
    file: &PinnedFile,
    bundle_dir: &Path,
    message: &str,
    band: (f64, f64),
) -> Result<(), String> {
    let dest = bundle_dir.join(file.rel);
    let url = bundle.url(file);
    let on_progress = |fraction: f64| emit_progress(app, "download", message, Some(band_percent(band, fraction)));
    if !file.gzip {
        return download_verified(&url, &dest, file.sha256, on_progress).await;
    }
    let archive = temp_path_beside(&dest, "gz");
    let result = match download_verified(&url, &archive, file.sha256, on_progress).await {
        Ok(()) => {
            let (archive, dest, size) = (archive.clone(), dest.clone(), file.size);
            blocking(move || gunzip_verified(&archive, &dest, size)).await
        }
        Err(error) => Err(error),
    };
    let _ = fs::remove_file(&archive);
    result
}

/// Start and end percent of file `index` out of `total` inside the download band. Pure.
fn file_band(index: usize, total: usize) -> (f64, f64) {
    let (start, end) = DOWNLOAD_BAND;
    let step = (end - start) / total.max(1) as f64;
    (start + step * index as f64, start + step * (index + 1) as f64)
}

/// Percent at `fraction` (0..=1) of `band`. Pure.
fn band_percent(band: (f64, f64), fraction: f64) -> f64 {
    band.0 + (band.1 - band.0) * fraction.clamp(0.0, 1.0)
}

/// Status of the engine `settings` select on `platform`, from the files under `models_dir`.
fn probe_status(models_dir: &Path, settings: &AppSettings, platform: Platform) -> SttModelStatus {
    let kind = resolve_engine(settings.stt_engine, platform);
    let shown_dir = models_dir.display().to_string();
    if let Some(reason) = unsupported_reason(kind, platform) {
        return unavailable_status(kind, default_label(kind), reason.to_string(), shown_dir);
    }
    match bundle_for(kind, settings.whisper_model) {
        Ok(bundle) => {
            let pending = pending_files(bundle, models_dir);
            bundle_status(bundle, &pending, shown_dir)
        }
        Err(reason) => unavailable_status(kind, default_label(kind), reason, shown_dir),
    }
}

/// Label of the bundle `kind` installs by default. Pure.
fn default_label(kind: EngineKind) -> &'static str {
    BUNDLES.iter().find(|bundle| bundle.engine == kind).map_or(kind.id(), |bundle| bundle.label)
}

fn unavailable_status(kind: EngineKind, label: &str, detail: String, models_dir: String) -> SttModelStatus {
    SttModelStatus {
        installed: false,
        engine: kind.id(),
        model_label: label.to_string(),
        detail,
        models_dir,
    }
}

/// Status of `bundle` given the files still `pending`. Pure.
fn bundle_status(bundle: &ModelBundle, pending: &[&PinnedFile], models_dir: String) -> SttModelStatus {
    let detail = if pending.is_empty() {
        format!("{} listo.", bundle.label)
    } else {
        let missing = pending.iter().map(|file| file.rel).collect::<Vec<_>>();
        format!("Faltan o no coinciden con su versión fijada: {}.", missing.join(", "))
    };
    SttModelStatus {
        installed: pending.is_empty(),
        engine: bundle.engine.id(),
        model_label: bundle.label.to_string(),
        detail,
        models_dir,
    }
}

/// Files of `bundle` that are absent or do not match their pin under `models_dir`.
fn pending_files<'a>(bundle: &'a ModelBundle, models_dir: &Path) -> Vec<&'a PinnedFile> {
    let dir = models_dir.join(bundle.dir);
    bundle.files.iter().filter(|file| !file_ready(file, &dir.join(file.rel))).collect()
}

/// Whether `path` holds `file`: the pinned size when known, and the SHA-256 for files installed
/// as downloaded (a decompressed file is checked by size only, its pin is the `.gz` hash).
fn file_ready(file: &PinnedFile, path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() || file.size.is_some_and(|size| size != metadata.len()) {
        return false;
    }
    file.gzip || sha256_of(path).is_ok_and(|actual| actual.eq_ignore_ascii_case(file.sha256))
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

/// Unique temporary path next to `dest`, ending in `.<tag>`.
fn temp_path_beside(dest: &Path, tag: &str) -> PathBuf {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let name = dest.file_name().and_then(OsStr::to_str).unwrap_or("model");
    parent.join(format!("{name}.{}.{tag}", unique_suffix()))
}

/// Writes through a temporary file beside `dest` and renames it into place only when `write`
/// succeeds. The temporary file is removed on any failure.
fn replace_via_temp(dest: &Path, write: impl FnOnce(&Path) -> Result<(), String>) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    let temp = temp_path_beside(dest, "partial");
    let result = write(&temp).and_then(|()| fs::rename(&temp, dest).map_err(io_error));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

/// Decompresses the gzip file `archive` into `dest`, checking the decompressed size when pinned.
fn gunzip_verified(archive: &Path, dest: &Path, expected_size: Option<u64>) -> Result<(), String> {
    replace_via_temp(dest, |temp| {
        let mut decoder = GzDecoder::new(File::open(archive).map_err(io_error)?);
        let mut out = File::create(temp).map_err(io_error)?;
        let written = io::copy(&mut decoder, &mut out)
            .map_err(|e| format!("No se pudo descomprimir {}: {e}", archive.display()))?;
        out.flush().map_err(io_error)?;
        match expected_size {
            Some(size) if size != written => Err(format!(
                "{} descomprimido mide {written} bytes; se esperaban {size}.",
                dest.display()
            )),
            _ => Ok(()),
        }
    })
}

/// Streams `url` to `dest` through a temporary file, checking its length and pinned SHA-256.
/// `on_progress` receives the downloaded fraction whenever it grows by a whole percent.
async fn download_verified(
    url: &str,
    dest: &Path,
    sha256: &str,
    mut on_progress: impl FnMut(f64),
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    let temp = temp_path_beside(dest, "download");
    let result = fetch_verified(url, &temp, sha256, &mut on_progress)
        .await
        .and_then(|()| fs::rename(&temp, dest).map_err(io_error));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

async fn fetch_verified(
    url: &str,
    dest: &Path,
    sha256: &str,
    on_progress: &mut impl FnMut(f64),
) -> Result<(), String> {
    let mut response = reqwest::get(url)
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|e| format!("No se pudo descargar {url}: {e}"))?;
    let expected_len = response.content_length();
    let mut file = File::create(dest).map_err(io_error)?;
    let mut hasher = Sha256::new();
    let mut received: u64 = 0;
    let mut last_percent: Option<u64> = None;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| format!("Descarga interrumpida ({url}): {e}"))?
    {
        hasher.update(&chunk);
        file.write_all(&chunk).map_err(io_error)?;
        received += chunk.len() as u64;
        if let Some(total) = expected_len.filter(|total| *total > 0) {
            let percent = (received.saturating_mul(100) / total).min(100);
            if last_percent != Some(percent) {
                last_percent = Some(percent);
                on_progress(percent as f64 / 100.0);
            }
        }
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

/// Last few non-empty stderr lines, enough to explain a failed step.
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
    use flate2::Compression;
    use flate2::write::GzEncoder;

    const WINDOWS_X64: Platform = Platform { os: "windows", arch: "x86_64" };
    const WINDOWS_ARM: Platform = Platform { os: "windows", arch: "aarch64" };
    const MAC_ARM: Platform = Platform { os: "macos", arch: "aarch64" };
    const MAC_INTEL: Platform = Platform { os: "macos", arch: "x86_64" };
    const LINUX: Platform = Platform { os: "linux", arch: "x86_64" };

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
    fn auto_selects_qwen3_on_windows_x64_tinyasr_on_macos_arm64_and_whisper_elsewhere() {
        assert_eq!(resolve_engine(SttEngine::Auto, WINDOWS_X64), EngineKind::Qwen3Asr);
        assert_eq!(resolve_engine(SttEngine::Auto, MAC_ARM), EngineKind::TinyAsr);
        assert_eq!(resolve_engine(SttEngine::Auto, MAC_INTEL), EngineKind::Whisper);
        assert_eq!(resolve_engine(SttEngine::Auto, WINDOWS_ARM), EngineKind::Whisper);
        assert_eq!(resolve_engine(SttEngine::Auto, LINUX), EngineKind::Whisper);
    }

    #[test]
    fn explicit_qwen3_asr_is_allowed_on_macos_and_never_an_auto_choice() {
        assert_eq!(resolve_engine(SttEngine::Qwen3Asr, MAC_ARM), EngineKind::Qwen3Asr);
        assert_eq!(resolve_engine(SttEngine::Qwen3Asr, MAC_INTEL), EngineKind::Qwen3Asr);
        assert_eq!(unsupported_reason(EngineKind::Qwen3Asr, MAC_ARM), None);
        assert_eq!(unsupported_reason(EngineKind::Qwen3Asr, MAC_INTEL), None);
        assert_ne!(resolve_engine(SttEngine::Auto, MAC_ARM), EngineKind::Qwen3Asr);
        assert_ne!(resolve_engine(SttEngine::Auto, MAC_INTEL), EngineKind::Qwen3Asr);
    }

    #[test]
    fn explicit_engine_choice_is_kept_and_checked_against_the_platform() {
        assert_eq!(resolve_engine(SttEngine::Whisper, WINDOWS_X64), EngineKind::Whisper);
        assert_eq!(resolve_engine(SttEngine::TinyAsr, MAC_INTEL), EngineKind::TinyAsr);
        assert_eq!(resolve_engine(SttEngine::Qwen3Asr, MAC_ARM), EngineKind::Qwen3Asr);

        assert_eq!(
            unsupported_reason(EngineKind::Qwen3Asr, WINDOWS_ARM),
            Some("Qwen3-ASR local está disponible en Windows x64 y macOS.")
        );
        assert_eq!(
            unsupported_reason(EngineKind::TinyAsr, MAC_INTEL),
            Some("TinyASR local está disponible en Windows x64 y macOS Apple Silicon.")
        );
        assert_eq!(unsupported_reason(EngineKind::TinyAsr, WINDOWS_X64), None);
        assert_eq!(unsupported_reason(EngineKind::TinyAsr, MAC_ARM), None);
        assert_eq!(unsupported_reason(EngineKind::Qwen3Asr, WINDOWS_X64), None);
        for platform in [WINDOWS_X64, MAC_ARM, MAC_INTEL, LINUX] {
            assert_eq!(unsupported_reason(EngineKind::Whisper, platform), None);
        }
    }

    #[test]
    fn engine_ids_match_the_worker_values() {
        assert_eq!(EngineKind::Qwen3Asr.id(), "qwen3_asr");
        assert_eq!(EngineKind::TinyAsr.id(), "tinyasr");
        assert_eq!(EngineKind::Whisper.id(), "whisper");
    }

    #[test]
    fn bundles_pin_the_mt_stt_layout_labels_and_full_hashes() {
        let layout = |bundle: &ModelBundle| {
            bundle.files.iter().map(|file| format!("{}/{}", bundle.dir, file.rel)).collect::<Vec<_>>()
        };
        assert_eq!(
            layout(&QWEN3_ASR_BUNDLE),
            [
                "qwen3-asr-0.6b/conv_frontend.onnx",
                "qwen3-asr-0.6b/encoder.int8.onnx",
                "qwen3-asr-0.6b/decoder.int8.onnx",
                "qwen3-asr-0.6b/tokenizer/vocab.json",
                "qwen3-asr-0.6b/tokenizer/tokenizer_config.json",
                "qwen3-asr-0.6b/tokenizer/merges.txt",
            ]
        );
        assert_eq!(layout(&TINYASR_BUNDLE), ["tinyasr/en-es-it-pt.tzf", "tinyasr/silero_vad.onnx"]);
        assert_eq!(
            layout(&WHISPER_SMALL_BUNDLE),
            [
                "whisper-small/small-encoder.int8.onnx",
                "whisper-small/small-decoder.int8.onnx",
                "whisper-small/small-tokens.txt",
            ]
        );
        assert_eq!(
            BUNDLES.map(|bundle| bundle.label),
            ["Qwen3-ASR 0.6B", "TinyASR (español)", "Whisper small"]
        );
        for bundle in BUNDLES {
            for file in bundle.files {
                assert_eq!(file.sha256.len(), 64, "{}", file.rel);
                assert!(file.sha256.chars().all(|c| c.is_ascii_hexdigit()), "{}", file.rel);
                assert_eq!(file.gzip, bundle.engine == EngineKind::TinyAsr, "{}", file.rel);
            }
        }
    }

    #[test]
    fn urls_use_the_pinned_revision_and_the_remote_path() {
        assert_eq!(
            TINYASR_BUNDLE.url(&TINYASR_BUNDLE.files[0]),
            "https://huggingface.co/TelegramMessenger/TinyASR/resolve/688bb321efd4609a4ff1378647faba0a6ce4e48e/models/en-es-it-pt.tzf.gz"
        );
        assert_eq!(
            WHISPER_SMALL_BUNDLE.url(&WHISPER_SMALL_BUNDLE.files[2]),
            "https://huggingface.co/csukuangfj/sherpa-onnx-whisper-small/resolve/8f3c18b358db4d1f2fc1eae49d75cd20989e4309/small-tokens.txt"
        );
        assert_eq!(
            QWEN3_ASR_BUNDLE.url(&QWEN3_ASR_BUNDLE.files[3]),
            "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/68818b2313fe77bd06f6a7c5068ff3ef59d02b8a/tokenizer/vocab.json"
        );
        assert_eq!(TINYASR_BUNDLE.files[0].size, Some(36_923_569));
        assert_eq!(TINYASR_BUNDLE.files[1].size, Some(2_204_103));
    }

    #[test]
    fn only_whisper_small_has_a_bundle() {
        assert_eq!(bundle_for(EngineKind::Whisper, WhisperSize::Small), Ok(&WHISPER_SMALL_BUNDLE));
        assert_eq!(
            bundle_for(EngineKind::Whisper, WhisperSize::Medium),
            Err("Whisper medium no tiene archivos fijados; elige Whisper small.".to_string())
        );
        assert_eq!(bundle_for(EngineKind::TinyAsr, WhisperSize::Tiny), Ok(&TINYASR_BUNDLE));
        assert_eq!(bundle_for(EngineKind::Qwen3Asr, WhisperSize::Base), Ok(&QWEN3_ASR_BUNDLE));
    }

    /// Bundle over tiny in-test files: `plain.txt` holds "hello", `packed.bin` is 5 bytes unpacked.
    const HELLO_SHA256: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
    const TEST_BUNDLE: ModelBundle = ModelBundle {
        engine: EngineKind::TinyAsr,
        label: "Prueba",
        dir: "test-bundle",
        repo: "owner/repo",
        revision: "rev",
        files: &[
            PinnedFile::plain("plain.txt", HELLO_SHA256, Some(5)),
            PinnedFile::gzip("packed.bin", "packed.bin.gz", HELLO_SHA256, 5),
        ],
    };

    fn pending_names(bundle: &ModelBundle, models: &Path) -> Vec<&'static str> {
        pending_files(bundle, models).iter().map(|file| file.rel).collect()
    }

    #[test]
    fn pending_lists_every_file_of_an_absent_bundle() {
        let scratch = tempfile::tempdir().unwrap();
        for bundle in BUNDLES {
            assert_eq!(pending_files(&bundle, scratch.path()).len(), bundle.files.len(), "{}", bundle.label);
        }
    }

    #[test]
    fn pending_checks_the_hash_of_plain_files_and_the_size_of_decompressed_ones() {
        let scratch = tempfile::tempdir().unwrap();
        let dir = scratch.path().join(TEST_BUNDLE.dir);
        fs::create_dir_all(&dir).unwrap();

        fs::write(dir.join("plain.txt"), "HELLO").unwrap();
        fs::write(dir.join("packed.bin"), "four").unwrap();
        assert_eq!(pending_names(&TEST_BUNDLE, scratch.path()), ["plain.txt", "packed.bin"]);

        fs::write(dir.join("plain.txt"), "hello").unwrap();
        fs::write(dir.join("packed.bin"), "other").unwrap();
        assert!(pending_names(&TEST_BUNDLE, scratch.path()).is_empty());
    }

    #[test]
    fn pending_accepts_a_tinyasr_pack_of_the_pinned_size() {
        let scratch = tempfile::tempdir().unwrap();
        let dir = scratch.path().join("tinyasr");
        fs::create_dir_all(&dir).unwrap();
        for file in TINYASR_BUNDLE.files {
            File::create(dir.join(file.rel)).unwrap().set_len(file.size.unwrap()).unwrap();
        }
        assert!(pending_files(&TINYASR_BUNDLE, scratch.path()).is_empty());

        File::create(dir.join("silero_vad.onnx")).unwrap().set_len(10).unwrap();
        assert_eq!(pending_names(&TINYASR_BUNDLE, scratch.path()), ["silero_vad.onnx"]);
    }

    #[test]
    fn bundle_status_is_ready_only_without_pending_files() {
        let ready = bundle_status(&TINYASR_BUNDLE, &[], "/m".into());
        assert!(ready.installed);
        assert_eq!(ready.engine, "tinyasr");
        assert_eq!(ready.model_label, "TinyASR (español)");
        assert_eq!(ready.detail, "TinyASR (español) listo.");
        assert_eq!(ready.models_dir, "/m");

        let missing = bundle_status(&QWEN3_ASR_BUNDLE, &[&QWEN3_ASR_BUNDLE.files[1]], "/m".into());
        assert!(!missing.installed);
        assert_eq!(missing.detail, "Faltan o no coinciden con su versión fijada: encoder.int8.onnx.");
    }

    #[test]
    fn probe_status_reports_unsupported_engines_and_unpinned_whisper_sizes() {
        let scratch = tempfile::tempdir().unwrap();
        let qwen = AppSettings { stt_engine: SttEngine::Qwen3Asr, ..AppSettings::default() };
        let status = probe_status(scratch.path(), &qwen, LINUX);
        assert!(!status.installed);
        assert_eq!(status.engine, "qwen3_asr");
        assert_eq!(status.model_label, "Qwen3-ASR 0.6B");
        assert_eq!(status.detail, "Qwen3-ASR local está disponible en Windows x64 y macOS.");

        let medium = AppSettings {
            stt_engine: SttEngine::Whisper,
            whisper_model: WhisperSize::Medium,
            ..AppSettings::default()
        };
        let status = probe_status(scratch.path(), &medium, MAC_ARM);
        assert!(!status.installed);
        assert_eq!(status.model_label, "Whisper small");
        assert_eq!(status.detail, "Whisper medium no tiene archivos fijados; elige Whisper small.");
    }

    #[test]
    fn probe_status_of_auto_reports_the_resolved_engine_files() {
        let scratch = tempfile::tempdir().unwrap();
        let status = probe_status(scratch.path(), &AppSettings::default(), MAC_ARM);
        assert!(!status.installed);
        assert_eq!(status.engine, "tinyasr");
        assert_eq!(
            status.detail,
            "Faltan o no coinciden con su versión fijada: en-es-it-pt.tzf, silero_vad.onnx."
        );
        assert_eq!(status.models_dir, scratch.path().display().to_string());

        let windows = probe_status(scratch.path(), &AppSettings::default(), WINDOWS_X64);
        assert_eq!(windows.engine, "qwen3_asr");
        let intel = probe_status(scratch.path(), &AppSettings::default(), MAC_INTEL);
        assert_eq!(intel.engine, "whisper");
    }

    #[test]
    fn status_serializes_without_a_python_flag() {
        let json = serde_json::to_value(bundle_status(&TINYASR_BUNDLE, &[], "/m".into())).unwrap();
        assert_eq!(json["modelLabel"], "TinyASR (español)");
        assert_eq!(json["modelsDir"], "/m");
        assert!(json.get("pythonReady").is_none());
    }

    fn gzip_bytes(data: &[u8]) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data).unwrap();
        encoder.finish().unwrap()
    }

    fn leftovers(dir: &Path) -> Vec<String> {
        fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".partial"))
            .collect()
    }

    #[test]
    fn gunzip_writes_the_decompressed_file_and_leaves_no_temporary_file() {
        let scratch = tempfile::tempdir().unwrap();
        let archive = scratch.path().join("pack.gz");
        fs::write(&archive, gzip_bytes(b"hello")).unwrap();
        let dest = scratch.path().join("out").join("pack.bin");

        gunzip_verified(&archive, &dest, Some(5)).unwrap();

        assert_eq!(fs::read(&dest).unwrap(), b"hello");
        assert!(leftovers(dest.parent().unwrap()).is_empty());
    }

    #[test]
    fn gunzip_rejects_a_wrong_size_and_keeps_the_previous_file() {
        let scratch = tempfile::tempdir().unwrap();
        let archive = scratch.path().join("pack.gz");
        fs::write(&archive, gzip_bytes(b"hello")).unwrap();
        let dest = scratch.path().join("pack.bin");
        fs::write(&dest, "old").unwrap();

        let error = gunzip_verified(&archive, &dest, Some(6)).unwrap_err();

        assert!(error.ends_with("descomprimido mide 5 bytes; se esperaban 6."), "{error}");
        assert_eq!(fs::read_to_string(&dest).unwrap(), "old");
        assert!(leftovers(scratch.path()).is_empty());
    }

    #[test]
    fn gunzip_reports_a_corrupt_archive_without_leftovers() {
        let scratch = tempfile::tempdir().unwrap();
        let archive = scratch.path().join("pack.gz");
        fs::write(&archive, b"not gzip").unwrap();
        let dest = scratch.path().join("pack.bin");

        let error = gunzip_verified(&archive, &dest, None).unwrap_err();

        assert!(error.starts_with("No se pudo descomprimir"), "{error}");
        assert!(!dest.exists());
        assert!(leftovers(scratch.path()).is_empty());
    }

    #[test]
    fn download_progress_is_split_per_file_inside_the_band() {
        assert_eq!(file_band(0, 2), (10.0, 50.0));
        assert_eq!(file_band(1, 2), (50.0, 90.0));
        assert_eq!(file_band(0, 0), (10.0, 90.0));
        assert_eq!(band_percent((10.0, 50.0), 0.5), 30.0);
        assert_eq!(band_percent((10.0, 50.0), 2.0), 50.0);
    }

    fn touch(path: &Path) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "bin").unwrap();
    }

    #[test]
    fn worker_override_wins_and_must_exist() {
        let scratch = tempfile::tempdir().unwrap();
        let custom = scratch.path().join("custom-worker");
        let sibling_exe = scratch.path().join("app").join("app-exe");
        touch(&sibling_exe.with_file_name(worker_file_name()));

        let error = find_worker_binary(Some(&custom), Some(&sibling_exe), scratch.path()).unwrap_err();
        assert_eq!(error, format!("MT_STT_WORKER apunta a {}, que no existe.", custom.display()));

        touch(&custom);
        assert_eq!(find_worker_binary(Some(&custom), Some(&sibling_exe), scratch.path()), Ok(custom));
    }

    #[test]
    fn worker_is_found_beside_the_app_then_in_the_debug_and_release_targets() {
        let scratch = tempfile::tempdir().unwrap();
        let root = scratch.path().join("repo");
        let exe = scratch.path().join("bundle").join("app-exe");
        let sibling = exe.with_file_name(worker_file_name());
        let debug = root.join("target/debug").join(worker_file_name());
        let release = root.join("target/release").join(worker_file_name());

        touch(&release);
        assert_eq!(find_worker_binary(None, Some(&exe), &root), Ok(release.clone()));
        touch(&debug);
        assert_eq!(find_worker_binary(None, Some(&exe), &root), Ok(debug.clone()));
        touch(&sibling);
        assert_eq!(find_worker_binary(None, Some(&exe), &root), Ok(sibling));
        assert_eq!(find_worker_binary(None, None, &root), Ok(debug));
    }

    #[test]
    fn missing_worker_error_names_every_searched_path() {
        let scratch = tempfile::tempdir().unwrap();
        let exe = scratch.path().join("bundle").join("app-exe");
        let error = find_worker_binary(None, Some(&exe), scratch.path()).unwrap_err();
        let name = worker_file_name();
        assert!(error.starts_with(&format!("No se encontró el motor de transcripción nativo ({name}).")), "{error}");
        for path in [
            exe.with_file_name(&name),
            scratch.path().join("target").join("debug").join(&name),
            scratch.path().join("target").join("release").join(&name),
        ] {
            assert!(error.contains(&path.display().to_string()), "{error}");
        }
        assert!(error.ends_with("o define MT_STT_WORKER."), "{error}");
    }

    #[test]
    fn worker_file_name_has_the_platform_extension() {
        let expected = if cfg!(windows) { "mt-stt-worker.exe" } else { "mt-stt-worker" };
        assert_eq!(worker_file_name(), expected);
    }

    #[test]
    fn dev_layout_uses_repo_models_only_when_they_hold_a_bundle() {
        let scratch = tempfile::tempdir().unwrap();
        let repo = scratch.path().join("repo");
        let data = scratch.path().join("data");
        let resources = scratch.path().join("res");
        fs::create_dir_all(repo.join("models")).unwrap();

        let empty = layout(Some(repo.clone()), resources.clone(), data.clone());
        assert_eq!(empty.models_dir, data.join("stt-models"));
        assert_eq!(empty.app_root, repo);

        fs::create_dir_all(repo.join("models/tinyasr")).unwrap();
        assert_eq!(layout(Some(repo.clone()), resources.clone(), data.clone()).models_dir, repo.join("models"));

        let installed = layout(None, resources.clone(), data.clone());
        assert_eq!(installed.app_root, resources);
        assert_eq!(installed.models_dir, data.join("stt-models"));
    }

    #[test]
    fn dev_root_is_found_from_the_app_folder() {
        let scratch = tempfile::tempdir().unwrap();
        touch(&scratch.path().join(DEV_MARKER));
        let app_dir = scratch.path().join("app/src-tauri");
        fs::create_dir_all(&app_dir).unwrap();
        assert_eq!(find_dev_root(&app_dir), Some(scratch.path().to_path_buf()));
        assert_eq!(find_dev_root(&scratch.path().join("elsewhere/a/b/c")), None);
    }

    #[test]
    fn error_tail_drops_python_decoration_lines() {
        let bytes = b"Traceback (most recent call last):\n  File \"x.py\", line 1\n    raise X\n~~~~~~~^^^^\nValueError: boom\n";
        let tail = stderr_tail(bytes);
        assert!(tail.contains("ValueError: boom"), "{tail}");
        assert!(!tail.contains("~~~"), "{tail}");
    }
}

# Meeting Transcriber

Aplicación de escritorio instalable (Tauri v2 + Rust) para macOS y Windows que graba audio del sistema y micrófono localmente, transcribe reuniones offline, guarda notas en Markdown/Obsidian, permite analizar notas existentes (`.md` o `.txt`) y genera reportes estructurados con IA local o mediante una API compatible con OpenAI.

## Instalación y primeros pasos

### Instaladores disponibles

- **macOS** (macOS 13.0 o superior): paquete `.app` e imagen `.dmg` (`Meeting Transcriber.app` / `Meeting Transcriber_<version>_<arch>.dmg`).
- **Windows** (Windows x64): instaladores `.msi` y `.exe` (NSIS).

### Qué incluye el instalador y qué se instala desde la app

El instalador empaqueta la aplicación de escritorio Tauri, el **worker nativo de transcripción en Rust** (`mt-stt-worker`, un sidecar de Tauri instalado junto al ejecutable de la app) y, en macOS, el capturador nativo `MeetingTranscriberAudio.app`.

**No** incluye Python, `uv`, `llama-server` ni modelos de transcripción o IA: los modelos y los runtimes de IA se descargan, verifican y gestionan desde la propia aplicación ya instalada. La transcripción **no necesita Python**.

### Requisitos previos y permisos del sistema

- **Python**: no hace falta para transcribir. Solo se usa para la IA local **MLX en Apple Silicon** (`mlx-lm` requiere Python `>= 3.11`; se recomiendan `3.11–3.14`), que la app instala con `uv` en un entorno aislado. En Windows y macOS Intel la IA local usa `llama-server` y tampoco necesita Python.
- **Permisos en macOS**: al iniciar una grabación, macOS solicitará permisos de **Micrófono** y **Grabación de pantalla** (necesario para capturar el audio del sistema mediante `ScreenCaptureKit`; la captura nativa de micrófono requiere macOS 15 o superior).
- **Audio en Windows**: captura audio del sistema (WASAPI loopback) y micrófono, con selector de dispositivos y buffer configurable desde la app.

## Aprovisionamiento desde la aplicación (runtimes y modelos)

### 1. Transcripción (STT)

La captura de audio, la transcripción y los marcadores de hablante corren en el worker nativo `mt-stt-worker` (Rust). La app lo lanza con `--gui-events` y lee sus eventos JSON por stdout; para detenerlo escribe `STOP` por stdin. El binario se busca en este orden: la variable `MT_STT_WORKER`, junto al ejecutable de la app (sidecar instalado) y, en desarrollo, `<repo>/target/{debug,release}/mt-stt-worker`.

Desde la pestaña **Transcripción (STT)**, al pulsar **Descargar modelo seleccionado**, la aplicación descarga desde Hugging Face **solo los archivos del motor seleccionado**, fijados a una revisión concreta. Cada archivo se verifica por SHA-256 (y tamaño) antes de moverse a su sitio. No instala Python, entornos virtuales ni paquetes `pip`.

| Motor (`TRANSCRIPTION_ENGINE`) | Plataformas | Tamaño | Carpeta en `stt-models/` |
| --- | --- | --- | --- |
| **Qwen3-ASR 0.6B** (`qwen3_asr`), int8 con sherpa-onnx | Windows x64 | ~1.0 GB (6 archivos) | `qwen3-asr-0.6b/` (`conv_frontend.onnx`, `encoder.int8.onnx`, `decoder.int8.onnx`, `tokenizer/vocab.json`, `tokenizer/tokenizer_config.json`, `tokenizer/merges.txt`) |
| **TinyASR** (`tinyasr`), pack `en-es-it-pt` | Windows x64 y macOS Apple Silicon | ~32 MB comprimido (36.9 MB + VAD de 2.2 MB) | `tinyasr/` (`en-es-it-pt.tzf`, `silero_vad.onnx`; se descargan en `.gz` y se descomprimen) |
| **Whisper small** (`whisper`), int8 con sherpa-onnx | Todas | ~375 MB (3 archivos) | `whisper-small/` (`small-encoder.int8.onnx`, `small-decoder.int8.onnx`, `small-tokens.txt`) |

- **Automático** (`auto`, por defecto) elige **Qwen3-ASR 0.6B** en Windows x64, **TinyASR** en macOS Apple Silicon y **Whisper small** en el resto (por ejemplo macOS Intel). Qwen3-ASR se eligió para Windows porque rinde mejor en español que los modelos pequeños.
- **Respaldos**: solo en `Automático`, si el motor preferido no carga (por ejemplo, su modelo no está instalado) el worker prueba, con un aviso, los siguientes motores disponibles: Qwen3-ASR → TinyASR → Whisper small. Un motor elegido explícitamente no cae a otro: informa su propio error.
- También puedes elegir **TinyASR (español)**, **Whisper** o **Qwen3-ASR (0.6B)** manualmente; las opciones que no existen en el equipo aparecen desactivadas. Whisper solo tiene fijado el tamaño `small`.
- Las configuraciones antiguas con el motor `whistle` (Cactus Whistle, ya retirado) se cargan como `tinyasr`.
- Los dispositivos de audio de Windows se listan con `mt-stt-worker --list-devices` (una línea JSON con micrófonos y altavoces).

### 2. Inteligencia artificial local o por API

Desde la pestaña **Inteligencia artificial** puedes activar el post-procesado con IA y elegir entre **Local** o **API**:

- **Runtime local**:
  - **macOS Apple Silicon (`aarch64`)**: la app descarga `uv` oficial (verificado por SHA-256) en `<app_local_data_dir>/mlx/bin/uv` y crea un entorno aislado con `mlx-lm`, con botones para **Instalar runtime** y **Actualizar runtime** desde PyPI.
  - **Windows (`x64` / `arm64`) y macOS Intel (`x64`)**: la app descarga `llama-server` desde los releases oficiales de `ggml-org/llama.cpp` en `<app_local_data_dir>/llama/` (o usa `llama-server` si ya está en `PATH`).
- **Modelos desde Hugging Face**:
  - En **Descargar de Hugging Face** pega `usuario/modelo` o la URL del repositorio (no requiere cuenta).
  - Antes de descargar, la app inspecciona el soporte de tool calling, la memoria RAM/VRAM y el espacio en disco (`Cabe`, `Justo` o `No cabe`), y permite elegir la cuantización GGUF cuando aplica.
  - La descarga es reanudable, verifica tamaño y SHA-256, y guarda el modelo en `<app_local_data_dir>/ai-models` (carpeta configurable).
  - Desde la misma pestaña puedes **Probar modelo** (arranca el servidor local y verifica respuesta) o **Eliminar** modelos instalados.
- **API externa**:
  - Permite conectar cualquier servicio compatible con OpenAI (`/v1/chat/completions`) configurando endpoint, nombre del modelo y API key.
  - **Timeout de la API** (`ai_timeout_seconds`): segundos máximos sin recibir datos del servidor (y para conectar) en cada solicitud a la API externa; un stream que sigue enviando tokens no se corta aunque supere ese tiempo en total. Por defecto `120`; rango aceptado `10`–`3600`. Se guarda en `settings.json` y no afecta al runtime local, que usa su propio límite de 600 s.
  - Las solicitudes usan streaming SSE (`stream: true`). Los errores transitorios (HTTP 5xx, incluido 524, timeouts y cortes de conexión) se reintentan hasta 3 intentos en total, con espera exponencial de 2 s y 6 s entre intentos; los 4xx no se reintentan.

## Uso de la aplicación

La interfaz se organiza en cinco pestañas y un icono en la bandeja del sistema:

1. **Sesión**:
   - Muestra el resumen de configuración activa (motor STT, carpeta de salida y estado de IA), temporizador y bloques guardados en vivo.
   - Controles de sesión: **Iniciar transcripción** / **Detener y guardar**, **Abrir nota** y **Re-analizar con IA** al finalizar.
   - **Analizar una nota existente**: permite seleccionar cualquier archivo `.md` o `.txt` ya transcrito y generar su reporte con IA.
   - Incluye el aviso legal y de consentimiento para los participantes.
2. **General y salida**:
   - **Carpeta de salida** (por defecto el vault de Obsidian de la plataforma).
   - **Idioma de transcripción** (`Español`, `Inglés`, `Automático`) e **Idioma del reporte** (`Español`, `Inglés`).
   - **Tema** (`Sistema`, `Oscuro`, `Claro`).
   - **Importar .env heredado**: migra la configuración de un archivo `.env` de versiones anteriores.
3. **Transcripción (STT)**:
   - Selección de motor (`Automático`, `TinyASR (español)`, `Whisper`, `Qwen3-ASR (0.6B)`), tamaño de Whisper (`small`) y descarga/estado del modelo.
   - **Marcar cambios de hablante** (MFCC calculado en Rust dentro del worker) y **Filtro de voz (VAD)** para Whisper.
   - Ajustes por plataforma: ganancias de audio del sistema y micrófono en **macOS**; selector de micrófono, altavoz/salida del sistema y buffer (`>= 0.2 s`) en **Windows**.
4. **Inteligencia artificial**:
   - Activar/desactivar IA, fuente (`Local` / `API`), gestión de runtime y modelos Hugging Face.
   - **Tamaño de contexto** (`2048–131072` tokens) y **Máximo de respuesta** (`128–16384` tokens).
   - **Usar configuración sugerida de Hugging Face**, **Desactivar modo thinking para tool calling** y overrides manuales (`Temperatura`, `Top P`, `Top K`, `Penalización de repetición`).
5. **Correcciones y reporte**:
   - **Mínimo de palabras en la transcripción** (por defecto `50`; por debajo de ese umbral guarda un aviso sin llamar a la IA) y **Reemplazar informe existente**.
   - **Reglas de corrección** ordenadas (buscar/reemplazar con opciones de mayúsculas y palabra completa).
   - **Skill de análisis (`meeting-report-analyst`)**: instrucciones editables con botón **Restablecer skill por defecto**.

### Bandeja del sistema

El icono en la bandeja del sistema ofrece **Mostrar sesión**, **Configuración** y **Salir**. Cerrar la ventana principal oculta la aplicación en segundo plano; al elegir **Salir** se detienen el worker de transcripción y el servidor local de IA.

## Almacenamiento en disco

- **Configuración**: `settings.json` en el directorio de configuración de la aplicación.
- **Runtimes y modelos gestionados por la app** (bajo `<app_local_data_dir>`):
  - `stt-models/`: modelos STT descargados (`qwen3-asr-0.6b/`, `tinyasr/`, `whisper-small/`). En un checkout de desarrollo se usa `<repo>/models/` si ya contiene alguna de esas carpetas.
  - `mlx/`: binario `uv` y versiones de `mlx-lm` (macOS Apple Silicon).
  - `llama/`: binario `llama-server` y librerías compartidas (Windows / macOS Intel).
  - `ai-models/`: modelos GGUF/MLX descargados desde Hugging Face (carpeta configurable).
- **Notas y reportes**: en la carpeta configurada en **General y salida** (por defecto el vault de Obsidian de la plataforma).

## Arquitectura del repositorio

- **`app/`**: interfaz web (`app/src/`) y backend Tauri (`app/src-tauri/`).
- **`crates/`**:
  - `mt-core`: configuración (`AppSettings`), reglas de corrección, conteo de palabras y renderizado/reemplazo atómico de reportes (`meeting-report-analyst`).
  - `mt-models`: inspección de repositorios Hugging Face, evaluación de memoria/tool-calling y descarga reanudable con verificación SHA-256.
  - `mt-ai`: cliente OpenAI-compatible, presupuesto de tokens, gestión del servidor local (`llama-server` / `mlx_lm`) y análisis map-reduce con progreso determinístico.
  - `mt-stt`: worker nativo de transcripción (`mt-stt-worker`): protocolo de eventos JSON-lines, captura macOS (helper Swift) y Windows (WASAPI), motores Qwen3-ASR, TinyASR y Whisper, y marcadores de hablante. Opciones: `--gui-events`, `--wav <archivo>` (prueba sobre WAV), `--models-dir <dir>`, `--mac-audio-helper <ruta>`, `--list-devices` y `--check` (Windows).
- **Scripts Python heredados (`meeting_transcriber.py`, `transcription_engines.py`, `windows_audio.py`)**: la app ya no los usa ni los empaqueta; se mantienen solo como referencia para las pruebas de paridad hasta retirarlos.
- **`macos/MeetingTranscriberAudio/`**: capturador nativo de audio del sistema y micrófono en macOS (`ScreenCaptureKit`).

## Compilación e instaladores

### macOS (`.app` y `.dmg`)

Requisitos: Xcode Command Line Tools, Rust (`cargo`) y `tauri-cli` (`cargo install tauri-cli --version "^2"`).

```bash
./scripts/build-macos.sh
```

El script compila primero el worker (`cargo build --release -p mt-stt --bin mt-stt-worker`), lo copia a `app/src-tauri/binaries/mt-stt-worker-<triple>` y después ejecuta `cargo tauri build` declarando el sidecar.
Genera `target/release/bundle/macos/Meeting Transcriber.app` y `target/release/bundle/dmg/Meeting Transcriber_<version>_<arch>.dmg` (por ejemplo `Meeting Transcriber_0.1.0_aarch64.dmg` con `cargo tauri build`, o `_arm64.dmg` si usa el respaldo con `hdiutil`).

### Windows (`.msi` y `.exe`)

En Windows x64:

```powershell
.\scripts\build-windows.ps1
```

Genera `target/release/bundle/msi/*.msi` y `target/release/bundle/nsis/*.exe`. Igual que en macOS, compila y copia antes el sidecar `mt-stt-worker-<triple>.exe`.

### Sidecar del worker y `cargo tauri build` manual

El sidecar **no** está declarado en `tauri.conf.json`, así que `cargo test` y `cargo clippy` funcionan sin el archivo `app/src-tauri/binaries/…`. Si ejecutas `cargo tauri build` a mano, haz los dos pasos de los scripts:

```bash
cargo build --release -p mt-stt --bin mt-stt-worker --target <triple>
mkdir -p app/src-tauri/binaries
cp target/<triple>/release/mt-stt-worker app/src-tauri/binaries/mt-stt-worker-<triple>   # .exe en Windows
cd app/src-tauri
cargo tauri build --target <triple> --config '{"bundle":{"externalBin":["binaries/mt-stt-worker"]}}'
```

En PowerShell, guarda ese JSON en un archivo y pasa su ruta a `--config`.

También se compila automáticamente en GitHub Actions (`.github/workflows/windows.yml`) para `x86_64-pc-windows-msvc` al hacer push a `main`, `feat/**` o tags `v*` (subiendo artefactos desde `target/x86_64-pc-windows-msvc/release/bundle/` y publicando release en tags `v*`). El DMG de macOS (`.github/workflows/macos.yml`, `aarch64-apple-darwin`) se genera en tags `v*`. Ambos flujos compilan el sidecar antes de `cargo tauri build`.

## Desarrollo y pruebas

```bash
# Linter y tests Rust
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Tests Python (scripts heredados y contrato frontend/backend; los heredados necesitan numpy)
python3 -m unittest discover -s tests

# Solo el contrato frontend/backend (sin dependencias)
python3 -m unittest discover -s tests -p 'test_gui_frontend_contract.py'

# Worker nativo sobre un WAV (modelos en <repo>/models o --models-dir)
cargo run -p mt-stt --bin mt-stt-worker -- --wav ejemplo.wav
```

Si trabajas con un entorno virtual local en `venv/`:

```bash
# macOS / Linux
venv/bin/python -m unittest discover -s tests
```

```powershell
# Windows
venv\Scripts\python.exe -m unittest discover -s tests
```

# Transcripción nativa en Rust (reemplaza el worker Python)

Proyecto: portar el pipeline de transcripción (captura de audio, mezcla, motores STT, marcadores de hablante y worker) de Python a Rust nativo, por fases verificables.

## Specs

- **S1** — Pipeline STT nativo en Rust. Cita: «mi idea es usar un transcriptor light y usar todo el proceso en python lo hace pesado y lento al abrir y no nativo, porque rust es mas nativo, busca en internet información sobre como podrias actualizar a RUST el proyecto idependiente del tiempo para un uso mas fluido, tomando en cuenta lo que existe actualmente y obvio es necesario probar todo». Entregable: crate `crates/mt-stt` con worker propio que habla el mismo protocolo JSON-lines que `meeting_transcriber.py`; captura WASAPI en Windows (crate `wasapi`), captura macOS vía helper Swift actual (y opcional `cidre` después), motores Qwen3-ASR (sherpa-onnx), TinyASR (crate `tinyasr`) y Whisper (sherpa-onnx/whisper-rs), marcadores de hablante en Rust.
- **S2** — Avance por pasos con reporte. Cita: «vamos paso primero paso 1, terminas y reportas, y vamos siguiente debido a que puede que no pueda estar pendiente y seguir en otro momento». Entregable: cada fase F0–F7 se completa, se verifica y se reporta al usuario antes de iniciar la siguiente.
- **S3** — Calidad de arquitectura. Cita: «la arquitectura debe estar completamente correcta, con reutilización de codigo con helpers, archivos reutilizables en caso de que aplique, buen uso de variables o constantes, tomando en cuenta programación funcional, tener en cuenta, que no debe existir codigo repetido, ni en front, ni en back». Entregable: módulos y helpers compartidos (mezcla, timeline, protocolo, formatos), constantes con nombre, funciones puras donde aplique, sin duplicación en front ni back; revisión en cada fase.
- **S4** — Motores. TinyASR reemplaza a Whistle (32 MB, pack `en-es-it-pt`), Qwen3-ASR 0.6B int8 sigue default en Windows, Whisper queda como respaldo universal; migración de settings `whistle` → `tinyasr`.
- **S5** — Paridad antes de borrar Python. Tests Python portados a Rust (eventos, mezcla macOS, captura Windows, marcadores), pruebas diferenciales Python-viejo vs Rust-nuevo sobre los mismos WAV/bloques, CI Windows+macOS y tag re-disparado; recién entonces se elimina `meeting_transcriber.py`, `transcription_engines.py`, `windows_audio.py` y sus tests.

## Tasks

- F0 [S1,S2] Spike de crates: compilar `sherpa-onnx` 2.0.4 (Qwen3-ASR), `tinyasr` 0.1.0 y `wasapi` 0.29 en macOS/Windows; medir build y latencia por bloque; confirmar API de VAD en 2.0.4 vs git.
- F1 [S1,S2] Crate `crates/mt-stt`: protocolo JSON-lines + trait `Transcriber` + motor TinyASR sobre WAV + tests portados de `test_gui_events.py`.
- F2 [S1,S2] Captura macOS en Rust: pipe del helper Swift + mezcla por timestamps + tests portados de `test_macos_*`.
- F3 [S1,S2] Captura Windows en Rust: WASAPI loopback + micrófono + recuperación/hot-swap + tests portados de `test_windows_audio.py` + smoke manual.
- F4 [S1,S4] Motores Rust: Qwen3-ASR (sherpa-onnx), Whisper (ggml/sherpa-onnx o whisper-rs), TinyASR; migración settings `whistle` → `tinyasr`; borrar cactus-needle.
- F5 [S1] Marcadores de hablante en Rust (MFCC 5 coefs + L2 > 25 con `rustfft`) y opcional diarización real con sherpa-onnx.
- F6 [S1,S3] Aprovisionamiento y UI: sin Python/venv/pip/uv para STT; `probe_status` nativo; README.
- F7 [S1,S5] Cierre: CI Windows+macOS, pruebas diferenciales, borrar código Python de STT, tag y release.

## Log

- **L1** (pedido, verbatim): «Tengo una duda, por que la arquitectura de windows no puede ser rust tambien como en macos ?»
- **L2** (pedido, verbatim): «el tema es que mi idea es usar un transcriptor light y usar todo el proceso en python lo hace pesado y lento al abrir y no nativo, porque rust es mas nativo, busca en internet información sobre como podrias actualizar a RUST el proyecto idependiente del tiempo para un uso mas fluido, tomando en cuenta lo que existe actualmente y obvio es necesario probar todo, eso es un proyecto,no por decirme que se debe probar no se va a tomar en cuenta es logico porque es logico en un proceso normal de desarrollo»
- **L3** (aprobación, verbatim): «Estamos de acuerdo con el proceso, podemos iniciar paso a paso, tener en cuenta que la arquitectura debe estar completamente correcta, con reutilización de codigo con helpers, archivos reutilizables en caso de que aplique, buen uso de variables o constantes, tomando en cuenta programación funcional, tener en cuenta, que no debe existir codigo repetido, ni en front, ni en back, analiza, y vamos paso primero paso 1, terminas y reportas, y vamos siguiente debido a que puede que no pueda estar pendiente y seguir en otro momento, por ahora inicia con el F0 y lo que acabo de decir»
- **Investigación de crates**: `sherpa-onnx` 2.0.4 (crates.io, ejemplo Rust `qwen3_asr.rs` con `OfflineQwen3ASRModelConfig`, linkeo estático por defecto), `tinyasr` 0.1.0 (Apache-2.0, CPU SIMD), `wasapi` 0.29.0, `cidre` 0.30.1 (ScreenCaptureKit opcional), `rubato` 5.2, `hound` 3.5, `rustfft`, `ort` 2.0.0-rc.15, `whisper-rs` 0.16.0. No usar el paquete PyPI `tinyasr` (GPL-3.0 de terceros).

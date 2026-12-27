# Qwen3-ASR en Windows como motor por defecto + timeout de IA configurable

Feature: tercer motor de transcripción local (Qwen3-ASR 0.6B int8 vía sherpa-onnx) para Windows x64, seleccionado por defecto, y campo configurable del timeout de la API de IA.
Superficies: `crates/mt-core`, `crates/mt-ai`, `app/src-tauri`, `app/src`, `transcription_engines.py`, `tests/`, `README.md`.

## Specs

- **S1** — Motor Qwen3-ASR por defecto en Windows x64. Cita: «la idea es que en windows aparece un tercero que seria el qwen3 TTS, y ademas, la idea es que sea el por defecto en windows». (El modelo de transcripción es Qwen3-ASR; Qwen3-TTS es síntesis de voz y no aplica.) Entregable: `SttEngine::Qwen3Asr`, elegido por `auto_engine` (Rust) y `resolve_engine` (Python) cuando el motor pedido es `auto` en Windows x64; Whistle y Whisper siguen seleccionables; si el modelo Qwen3-ASR no está instalado, el worker debe caer a Whisper/Whistle con un aviso en vez de fallar.
- **S2** — Modelo liviano 0.6B cuantizado. Cita: «me gustaria 0.6, pero no con ese peso, tenia entendido que habia version como de 600 MB o cercano». Entregable: único modelo ofrecido `Qwen3-ASR-0.6B` int8 de sherpa-onnx (`conv_frontend.onnx` 44 MB, `encoder.int8.onnx` 182 MB, `decoder.int8.onnx` 756 MB y `tokenizer/{vocab.json,merges.txt,tokenizer_config.json}`; total ~1.0 GB), cada archivo verificado por SHA-256. No se ofrece 1.7B en esta entrega.
- **S3** — Velocidad en i5/i7. Cita: «se usara en compiutadores con procesadores intel core i 5 y i7, algunos ultra, pero debe responde rapido». Entregable: inferencia offline en CPU con sherpa-onnx (sin torch, sin proceso externo), `num_threads` acotado a los núcleos disponibles, por bloque de 30 s. Criterio de aceptación en hardware real: ≤10 s por bloque de 30 s; si no se cumple, Qwen3-ASR queda opt-in y Whisper sigue por defecto.
- **S4** — Español. Cita: «parece que en español da mejor resultado». Entregable: con idioma de transcripción `es`, el stream de sherpa-onnx fuerza `language=Spanish`; con `auto` se deja la autodetección del modelo.
- **S5** — Timeout de IA configurable. Cita: «quiero agregar algo en la parte de modelo de IA, poder aumentar el tiempo de timeout, esta por defecto en 120 segundos, pero quisiera personalizarlo a libertat debido a que puse una API y demoro mas que eso y se cancelo el request». Entregable: `AppSettings.ai_timeout_seconds` con default 120, rango aceptado 10–3600, campo numérico en la pestaña Inteligencia artificial, persistido en `settings.json` y aplicado en `api_model_config`; el camino local conserva su override de 600 s.
- **S6** — Tag de cierre. Cita: «al final de implementar se debe ejecutar el mismo tag existente para que se pueda ejecutar el action de github». Entregable: tras los commits de la feature, re-disparar el workflow `Windows installers` empujando el tag existente `v0.1.1-desktop.1` apuntando al commit final.

## Tasks

- T1 [S5] Timeout de IA configurable: `AppSettings.ai_timeout_seconds`, `api_model_config`, `SettingsUpdate`/`SettingsView`, campo en `app/src/index.html`, tests — commit `feat(ai): make the API request timeout configurable`
- T2 [S1,S2,S4] Motor Qwen3-ASR: `SttEngine::Qwen3Asr`, resolución auto/selección en Rust y Python, `Qwen3AsrTranscriber` (sherpa-onnx) con fallback, tests — commit `feat(stt): add the local Qwen3-ASR engine for Windows`
- T3 [S2,S3] Aprovisionamiento y UI: wheel `sherpa-onnx`, bundle 0.6B int8 con SHA-256, `probe_status`/`engine_import_ready`, opción en UI, README — commit `feat(stt): provision and surface the Qwen3-ASR model on Windows`
- T4 [S3] Verificación: `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `python3 -m unittest discover -s tests`; spike de velocidad en Windows real pendiente del usuario
- T5 [S6] Re-disparar el action con el tag existente

## Log

- **L1** (pedido original, verbatim): «Realiza una investigación sobre qwen3 TTS, parece que es mucho mejor que whistle y whisper small, porque en windows es muy malos los 2 anteriors, evalua la posibilida de implementarlo, la idea es que en windows aparece un tercero que seria el qwen3 TTS, y ademas, la idea es que sea el por defecto en windows, parece que en español da mejor resultado, validado en internet, ademas, quiero agregar algo en la parte de modelo de IA, poder aumentar el tiempo de timeout, esta por defecto en 120 segundos, pero quisiera personalizarlo a libertat debido a que puse una API y demoro mas que eso y se cancelo el request, inicia y presenta plan de implementacion»
- **L2** (corrección, verbatim): «existe searxng.mtmed.site, mi sitio para busqueda en internet, si lo usas puedes tener mejor información»
- **L3** (decisiones, verbatim): «Un momento me gustaria 0.6, pero no con ese peso, tenia entendido que habia version como de 600 MB o cercano, porque si lo pones completo pues en windows la velocidad de transcripción del proyecto sera mas demorada que la de escritura , es asi, ? analiza bien pues se usara en compiutadores con procesadores intel core i 5 y i7, algunos ultra, pero debe responde rapido» / «Solo presenta el plan con lo analizado para aprobación»
- **L4** (verbatim): «Un momento al final, quisiera saber si podria transcribir a la velocidad esperada en windows ? responde solamente»
- **L5** (aprobación y cierre, verbatim): «Listo , al final de implementar se debe ejecutar el mismo tag existente para que se pueda ejecutar el action de github»
- **Evidencia de investigación**: Qwen3-ASR-0.6B = 938M params, 1.87 GB BF16; bundle sherpa-onnx int8 ~1.0 GB (sha256 por archivo en HF `csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25`); ONNX int4 en Windows nativo RTF 0.17 (0.6B) / 0.29 (1.7B); i5-1035G1: whisper.cpp small RTF 1.93 y qwen-asr C 1.21; FLEURS español: Qwen3-ASR-1.7B 3.38 vs Whisper-large-v3-turbo 3.62.
- **Slice boundary** (evidencia): commits `ca0bb5d` (limpieza de instaladores legados) y `4bcb309` (README + tarea ODD previa) son trabajo pendiente en el árbol al iniciar la feature; la feature empieza en `3093aa4` (este documento). Los commits de T1–T3 se agrupan por unidad de trabajo, ≤ ~400 líneas cada uno.

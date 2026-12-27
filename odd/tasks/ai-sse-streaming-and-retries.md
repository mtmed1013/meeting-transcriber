# Streaming SSE y reintentos en el cliente de IA (evitar HTTP 524 en "Analizar con IA")

Feature: pasar las requests del cliente OpenAI-compatible (`crates/mt-ai`) a streaming SSE y reintentar fallos transitorios (5xx / timeout / transporte) para que un 524 de Cloudflare o un corte aislado no aborte todo el análisis de una nota.

## Specs

- **S1** — Streaming SSE en todas las llamadas de chat. El cliente de `crates/mt-ai` envía `"stream": true` en `request_body` y `tools_request_body`, y `post_completion` lee la respuesta incrementalmente (`text/event-stream`) acumulando `delta.content`, `delta.tool_calls` (por índice: `id`, `function.name`, `function.arguments` fragmentados) y `finish_reason`, hasta `data: [DONE]`; el resultado final debe ser el mismo que hoy se parsea del JSON no-streaming (tanto `chat_complete` como `chat_with_tools`, map, reduce y loop de herramientas). Si el servidor responde `application/json` pese a `stream: true` (compatibilidad con servidores locales que ignoren el flag), la respuesta se parsea como JSON no-streaming. Cita del usuario: «Entiendo podemos implementar y volver a hacer push y merge con main con el mismo tag, para que actions ejecute y genere el instalador nuevamente».
- **S2** — Reintentos por request. Ante status HTTP 5xx (incluido 524), timeout del cliente o error de transporte antes de completar la respuesta, se reintenta la request hasta 3 intentos totales con backoff exponencial (p. ej. 2 s y 6 s); los 4xx no se reintentan, y errores de contrato como `ContextOverflow` no se enmascaran. Un fallo definitivo de una request sigue abortando el análisis como hoy (sin reintentos extra en `light_analyst`). Cita del usuario: misma frase de S1 (aprobación de la propuesta «streaming SSE en provider.rs (con acumulación de tool_calls) y … un reintento por ronda/chunk ante 5xx o timeout»).
- **S3** — Cierre: merge de la rama a `main`, push de `main`, re-apuntar el tag existente `v0.1.1-desktop.1` al commit final y force-push del tag para que los workflows `Windows installers` y `macOS installer` publiquen los instaladores de nuevo. Cita: «volver a hacer push y merge con main con el mismo tag, para que actions ejecute y genere el instalador nuevamente».

## Tasks

- T1 [S1] Streaming SSE en `crates/mt-ai/src/provider.rs` (request bodies, lectura de stream, acumulación de content/tool_calls/finish_reason, fallback JSON) + tests.
- T2 [S2] Reintentos con backoff en la capa HTTP (5xx / timeout / transporte, máximo 3 intentos; 4xx sin retry) + tests.
- T3 [S1,S2] README (nota de streaming y reintentos) + verificación: `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `venv/bin/python -m unittest discover -s tests`.
- T4 [S3] Merge a `main`, push y re-tag de `v0.1.1-desktop.1` → Actions.

## Log

- **L1** (reporte del usuario, verbatim): «Tengo una reunión re chica y empezo a fallar por la solicitud al modelo falló: HTTP 524: error code: 524, no entendi por que ? algo se mesclo con el tema de la API, ? en mi motor omniroute dice que la solicitud fue cancelada, osea que paso algo interno, investiga que pasa ?»
- **L2** (aclaración, verbatim): «Explicame algo, noe ntendi el proceso de que pasar streaming a true ? en donde , eso fallo no por la transcripción use la opción de seleccionar una rchivo y analizar con IA»
- **L3** (aprobación, verbatim): «Entiendo podemos implementar y volver a hacer push y merge con main con el mismo tag, para que actions ejecute y genere el instalador nuevamente»
- **Evidencia del reporte**: el mensaje «la solicitud al modelo falló: HTTP 524: …» sale de `crates/mt-ai/src/provider.rs:277-290` (status no-2xx → `AiError::RequestFailed`); el timeout del cliente se ve distinto (`AiError::Timeout`, `error.rs:18-19`). `request_body` (`provider.rs:391`) y `tools_request_body` (`provider.rs:358`) mandan `stream: false`; `post_completion` lee todo con `response.text()` (`:281-283`). Sin reintentos: `light_analyst.rs:394-415` (map), `:454-455` (reduce) y `:553-556` (tool loop) propagan con `?`. `enable_thinking` solo se manda a endpoints loopback (`provider.rs:372-374`). Workflow `windows.yml` publica el release solo en push de tags `v*`; `macos.yml` igual. `reqwest` del workspace ya tiene la feature `stream`.

# Acumulación robusta de tool_calls en streaming SSE

Bugfix: el acumulador SSE de `crates/mt-ai/src/provider.rs` concatena a ciegas `function.name`, `function.arguments` e `id` de cada fragmento de `tool_calls`; con un servidor/proxy que repite el nombre o manda argumentos acumulados (en vez de deltas), la tool `save_meeting_report` llega con nombre inválido o argumentos con JSON roto y el análisis de una nota no guarda reporte.

## Specs

- **S1** — El acumulador debe aceptar tanto deltas puros como valores acumulados en `id`, `function.name` y `function.arguments`: si el fragmento nuevo es igual al acumulado se ignora; si el nuevo empieza con el acumulado se reemplaza por el nuevo (acumulado); en cualquier otro caso se concatena (delta puro). Aclaración: cuando `current` es un objeto JSON cerrado (`…}`) y el fragmento lo extiende con más campos, se considera acumulado si `fragment` empieza con `current` sin la llave de cierre (regla `extends_closed_json`), porque el prefijo literal no coincide. El `type` sigue tomando el primer valor no vacío, y el `index` sigue agrupando por fragmento. Cita del usuario: «cuando el modelo por API esta tratando de analizar todo, en el proceso de streaming no alcanza a llamar a la tool de save_report y no esta registrando nada, analiza si es posible lo que estoy diciendo» y «Si, implementa».
- **S2** — Un stream SSE con una tool call `save_meeting_report` (nombre repetido y/o argumentos acumulados por el servidor) debe terminar en un reporte guardado, no en «el modelo no llamó a save_meeting_report». Cita del usuario: misma frase de S1.

## Tasks

- T1 [S1] Reglas de fusión en `StreamAccumulator::apply` (id, name, arguments) + tests unitarios en `crates/mt-ai/src/provider.rs`.
- T2 [S2] Test end-to-end en `crates/mt-ai/src/light_analyst.rs` con respuesta SSE de `save_meeting_report` (al menos con nombre repetido y argumentos acumulados) que compruebe que el reporte se arma y se guarda.
- T3 [S1,S2] Verificación: `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `venv/bin/python -m unittest discover -s tests`; commit, merge a `main`, push y re-tag `v0.1.1-desktop.1`.

## Log

- **L1** (reporte, verbatim): «Vale una duda, no se si por el cambio pues este pasando esto , cuando el modelo por API esta tratando de analizar todo, en el proceso de streaming no alcanza a llamar a la tool de save_report y no esta registrando nada, analiza si es posible lo que estoy diciendo»
- **L2** (aprobación, verbatim): «Si, implementa»
- **Evidencia**: `provider.rs:464-500` (`apply`) hace `push_str` incondicional para `id`, `name`, `arguments`; `light_analyst.rs:256-267` lee `call_name`/`call_arguments` y cae a `{}` si los argumentos no parsean; `light_analyst.rs:575` falla con `NO_REPORT_MESSAGE` («el modelo no llamó a save_meeting_report…»); `report_pipeline.rs:177-183` deja la nota con transcript + «⚠️ Reporte IA no generado». Tests existentes de SSE (`provider.rs:1071`, `:1147`) solo cubren deltas puros.
- **T1/T2 hechos**: `merge_fragment` + `extends_closed_json` en `provider.rs` (id, name, arguments), tests unitarios SSE y test end-to-end `a_streamed_save_call_with_repeated_name_and_cumulative_arguments_produces_the_report` en `light_analyst.rs`. Evidencia: `cargo test -p mt-ai` 98 passed; `cargo test --workspace` 171/98/96/64 passed, 0 failed; `cargo clippy --workspace --all-targets -- -D warnings` OK. Tests Python no se pudieron correr porque el `venv/` del repo ya no está en disco (no tocados por este cambio).

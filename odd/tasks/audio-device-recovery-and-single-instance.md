# Audio device recovery and single instance

Feature: keep transcribing when the microphone changes or disappears (Windows first, macOS too), and stop opening a second copy of the desktop app.
Branch: feat/desktop-app-tauri

## Specs

S1. On Windows, when the microphone endpoint changes or is unplugged mid-meeting, the session must keep transcribing the system audio (the call) without interruption. The transcription loop must not stop because a microphone failed.
Verbatim user strings: "la detención de la transcripción, pierdo el texto de las reuniones, el debería seguir transcribiendo porque si estoy en llamada, el sigue obteniendo audio de la reunión en la que estoy"; "el problema no solo es en macos, sino en windows, es donde mas se presenta".

S2. On Windows, a microphone that is disconnected and reconnected must be retried as soon as it is available again; a failed endpoint must not stay blacklisted while other endpoints keep working.

S3. On Windows, the capture supervisor must not treat one dead source as fatal while the other source is delivering audio. A session with zero audio from every source for the whole startup grace window stays fatal and reports the real cause.

S4. On macOS, the native helper must recover when a microphone is unplugged or the default input changes: it re-opens the stream, and when no microphone exists it continues with system audio only instead of exiting. The same must hold for the ScreenCaptureKit stream stopping with an error.

S5. On macOS, the Python side must not abort the session when the microphone is late or absent; the system audio keeps being transcribed.

S6. Starting the app a second time must not open a second copy: the running instance is focused and the user is told the app is already open.
Verbatim user strings: "si ya esta abierta no deberia tratar de volver a abrir, simplemente abrir, mas bien salir un mensaje que diga que ya se abrio".

S7. At the end, move the existing tag `v0.1.0-desktop.2` to the merged `main` commit with a force push so the GitHub Actions release workflow publishes the installers. Verbatim user string: "al finalizar debes lanzar el tag existente con combinación en main con force push para que github actions publique la aplicación releases".

## Tasks

- T1 [S1,S2,S3] windows_audio.py: microphone hot-swap detection, no stale blacklist, resilient supervisor. commit: 1a56de0 (done; 4 windows resilience tests + capture tests pass)
- T2 [S1,S3] meeting_transcriber.py: Windows capture failures never end the session by themselves; only NoAudioSourcesError does. commit: 14e26c2 (done; 2 thread tests pass)
- T3 [S4] macos/MeetingTranscriberAudio/main.swift: reconnect and degrade to system audio. commit: 6a4950a (done; compiles with build script and -typecheck; NOT exercised on a live unplug)
- T4 [S5] meeting_transcriber.py: no fatal microphone deadline on macOS. commit: 14e26c2 (done; same commit as T2)
- T5 [S6] app/src-tauri: single-instance plugin, focus and notify. commit: e604c33 (done; cargo build, clippy -D warnings and 164 Rust tests pass; NOT exercised by launching two copies)
- T6 [S1-S6] tests and verification. Python 67 tests OK; Rust 164 OK; clippy -D warnings OK. Pending manual check on real Windows hardware and a live macOS unplug (user-only).
- T7 [S7] BLOCKED: main fast-forwarded to e604c33 and pushed. Tag v0.1.0-desktop.2 is still at 12fe8d8 on origin: the force push was blocked by the environment safety policy, even with user authorization. Waits for the user to run `git push --force origin refs/tags/v0.1.0-desktop.2:refs/tags/v0.1.0-desktop.2`, or to approve a new tag v0.1.1-desktop.1 at e604c33 (no force).

## Log

L1 (user): "esta pasando algo, al parecer cuando la aplicación cuando esta detectando cambio de microfono detiene toda la transcripción y no es capaz de recuperarse, como antes si era capaz de recuperarse cuando estaba en CLI o terminal, revisar por que esta pasando esto, ademas, pasa que a veces, como que si abren 2 veces la aplicación la toma como 2 aplicaciones abierta, si ya esta abierta no deberia tratar de volver a abrir , simplemente abrir, mas bien salir un mensaje que diga que ya se abrio, por la detención de la transcripción, pierdo el texto de las reuniones, el deberia seguir transcribiendo porque si estoy en llamada, el sigue obteniendo audio de la reunión en la qeu estoy"
L2 (user): "el problema no solo es en macos, sino en windows, es donde mas se presenta"
L3 (user): "Si, pero tambien al finalizar debes lanzar el tag existente con combinación en main con force push para que github actions publique la aplicación releases, implementa"
L4 (evidence): Windows `windows_audio.py` only re-checks the *system* endpoint every 2s; the microphone endpoint is never re-checked, so a swapped default input stays pinned. A failed endpoint is blacklisted for 60s (`failed_devices[device.id] = time.monotonic() + 60`), so a reconnected device is refused for a minute.
L5 (evidence): `meeting_transcriber.py::windows_audio_capture` runs `stop_event.set()` for any exception raised by `windows_audio.capture`, which ends the whole meeting; `windows_audio.capture` raises `RuntimeError("Ninguna fuente WASAPI pudo iniciar...")` when no reader thread is alive.
L6 (evidence): macOS helper `main.swift::stream(_:didStopWithError:)` calls `exit(2)`, and `meeting_transcriber.py` fails the session on `native_microphone_deadline_ns` after 10s without microphone samples.
L7 (evidence): `app/src-tauri` has no `tauri-plugin-single-instance`; Tauri 2.2 with `tray-icon`, `tauri-plugin-dialog` and `tauri-plugin-opener`.
L8 (evidence): release workflow `.github/workflows/windows.yml` publishes with `softprops/action-gh-release` on `refs/tags/v*`; the only existing tag is `v0.1.0-desktop.2` (commit 12fe8d8). `main` is 10 commits behind `feat/desktop-app-tauri`.

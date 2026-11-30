"""Independent shared-mode WASAPI readers and a bounded-latency mixer."""

import argparse
import contextlib
import ctypes
import json
import os
import queue
import sys
import threading
import time
import warnings
from collections import deque
from contextlib import contextmanager

import numpy as np

# An endpoint that fails to open is retried after this short pause; the penalty is
# cleared as soon as the endpoint disappears, so re-plugging works immediately.
DEVICE_RETRY_PENALTY_SECONDS = 10.0
# A source that stops delivering blocks (a hanging controller call) is reopened.
SOURCE_STALL_SECONDS = 10.0
# A session where no source ever delivers audio is a configuration error, not silence.
STARTUP_GRACE_SECONDS = 20.0


class NoAudioSourcesError(RuntimeError):
    """No source delivered audio inside the startup grace window; the session is unusable."""


@contextmanager
def com_thread():
    """COM apartments belong to threads, not to the SoundCard import."""
    ole32 = ctypes.OleDLL("ole32")
    result = ole32.CoInitializeEx(None, 0)
    if result not in (0, 1):
        raise RuntimeError(f"No se pudo inicializar COM: {result:#x}")
    try:
        yield
    finally:
        ole32.CoUninitialize()


def select_device(sc, source, microphone_name, speaker_name):
    if source == "microphone":
        return sc.get_microphone(microphone_name) if microphone_name else sc.default_microphone()
    speaker = sc.get_speaker(speaker_name) if speaker_name else sc.default_speaker()
    # IDs disambiguate a microphone and a loopback both named "Audio remoto".
    device = sc.get_microphone(id=speaker.id, include_loopback=True)
    if not device.isloopback:
        raise RuntimeError("El dispositivo seleccionado no es un loopback WASAPI")
    return device


def microphone_candidates(sc, microphone_name=""):
    """Try the configured/default mic first, then prefer built-in inputs."""
    result = []
    if microphone_name:
        try:
            result.append(sc.get_microphone(microphone_name))
        except Exception as error:
            print(f"⚠️ No se encontró WINDOWS_MICROPHONE='{microphone_name}': "
                  f"{type(error).__name__}: {error!r}; buscando entradas disponibles")
    try:
        preferred = sc.default_microphone()
        if all(device.id != preferred.id for device in result):
            result.append(preferred)
    except Exception as error:
        print(f"⚠️ No se pudo consultar el micrófono predeterminado: "
              f"{type(error).__name__}: {error!r}")
    try:
        available = sc.all_microphones(include_loopback=False)
    except TypeError:
        available = sc.all_microphones()

    integrated_terms = (
        "array", "integrated", "internal", "built-in", "builtin",
        "realtek", "conexant", "intel smart sound", "microphone array",
    )
    available.sort(key=lambda device: (
        0 if any(term in device.name.casefold() for term in integrated_terms) else 1,
        device.name.casefold(),
    ))
    seen = {device.id for device in result}
    for device in available:
        if not getattr(device, "isloopback", False) and device.id not in seen:
            result.append(device)
            seen.add(device.id)
    return result


class Timeline:
    """Align sample spans using an estimated monotonic capture timeline."""

    def __init__(self, rate):
        self.rate = rate
        self.chunks = deque()

    def append(self, start, samples):
        self.chunks.append((start, samples))

    def read(self, start, frames):
        end = start + frames / self.rate
        output = np.zeros(frames, dtype=np.float32)
        covered = np.zeros(frames, dtype=bool)
        for chunk_start, samples in self.chunks:
            left = max(0, int(round((chunk_start - start) * self.rate)))
            offset = max(0, int(round((start - chunk_start) * self.rate)))
            count = min(frames - left, len(samples) - offset)
            if count > 0:
                output[left:left + count] = samples[offset:offset + count]
                covered[left:left + count] = True
        while self.chunks and self.chunks[0][0] + len(self.chunks[0][1]) / self.rate <= end:
            self.chunks.popleft()
        if self.chunks and self.chunks[0][0] < end:
            chunk_start, samples = self.chunks[0]
            drop = min(len(samples), max(0, int(round((end - chunk_start) * self.rate))))
            self.chunks[0] = (chunk_start + drop / self.rate, samples[drop:])
        return output, int(covered.sum())


def current_endpoint_id(sc, source, microphone_name="", speaker_name=""):
    """Endpoint the system currently prefers for a source; None when unreadable."""
    try:
        if source == "microphone":
            device = (sc.get_microphone(microphone_name) if microphone_name
                      else sc.default_microphone())
        else:
            device = select_device(sc, source, microphone_name, speaker_name)
    except Exception:
        return None
    return getattr(device, "id", None)


def capture(output_queue, stop_event, error_queue, rate=16000,
            microphone_name="", speaker_name="", buffer_seconds=1.0,
            startup_grace_seconds=None):
    import soundcard as sc

    grace = (STARTUP_GRACE_SECONDS if startup_grace_seconds is None
             else startup_grace_seconds)
    packets = queue.Queue()
    local = threading.local()
    labels = {"microphone": "micrófono", "system": "loopback"}
    state_lock = threading.Lock()
    states = {source: {"last": time.monotonic(), "level": None, "gaps": 0,
                       "active": False, "frames": 0, "peak": 0.0,
                       "device": ""} for source in labels}
    original_warning = warnings.showwarning

    def report_warning(message, category, filename, lineno, file=None, line=None):
        source = getattr(local, "source", None)
        if source and "data discontinuity in recording" in str(message):
            with state_lock:
                states[source]["gaps"] += 1
            return
        original_warning(message, category, filename, lineno, file=file, line=line)

    generations = {source: 0 for source in labels}

    def reader(source, generation):
        local.source = source

        def current():
            with state_lock:
                return generations[source] == generation

        try:
            with com_thread():
                failures = 0
                failed_devices = {}
                penalty_signature = frozenset()
                preferred = None
                while not stop_event.is_set() and current():
                    observed = current_endpoint_id(
                        sc, source, microphone_name, speaker_name)
                    if observed is not None:
                        if preferred is not None and observed != preferred:
                            print(f"🔄 Cambió el dispositivo de {labels[source]} "
                                  f"(nuevo id={observed}); se reabre")
                            failed_devices.clear()
                        preferred = observed
                    try:
                        if source == "microphone":
                            devices = microphone_candidates(sc, microphone_name)
                        else:
                            devices = [select_device(sc, source, microphone_name, speaker_name)]
                    except Exception as error:
                        failures += 1
                        delay = min(2 ** min(failures, 4), 5)
                        print(f"⚠️ No se pudieron consultar dispositivos de {labels[source]}: "
                              f"{type(error).__name__}: {error!r}; reintento en {delay}s")
                        stop_event.wait(delay)
                        continue
                    listed = {device.id for device in devices}
                    signature = frozenset(listed)
                    if signature != penalty_signature:
                        # Hardware topology changed: retry every endpoint, including
                        # the ones that failed while the old set was in place.
                        if failed_devices:
                            print(f"🔄 Cambió la lista de dispositivos de {labels[source]}; "
                                  f"se reintentan todos")
                            failed_devices.clear()
                        penalty_signature = signature
                    # A device that disappeared is retried as soon as it returns:
                    # the penalty only guards endpoints that are present and broken.
                    for device_id in [key for key in failed_devices if key not in listed]:
                        failed_devices.pop(device_id, None)
                    opened = False
                    reopened = False
                    backed_off = False
                    for index, device in enumerate(devices):
                        if stop_event.is_set() or not current():
                            break
                        if failed_devices.get(device.id, 0) > time.monotonic():
                            continue
                        try:
                            print(f"🎙️ Probando {labels[source]}: {device.name} (id={device.id})")
                            with device.recorder(samplerate=rate, channels=2,
                                                 blocksize=int(rate * buffer_seconds),
                                                 exclusive_mode=False) as recorder:
                                if source == "microphone":
                                    if index:
                                        print(f"🔁 Micrófono predeterminado no disponible; usando respaldo: {device.name}")
                                    else:
                                        print(f"✅ Micrófono seleccionado: {device.name}")
                                with state_lock:
                                    states[source]["device"] = device.name
                                    states[source]["active"] = True
                                opened = True
                                cursor = time.monotonic()
                                check_at = cursor + 2
                                first = True
                                while not stop_event.is_set() and current():
                                    data = recorder.record(numframes=rate // 20)
                                    now = time.monotonic()
                                    samples = np.nan_to_num(np.mean(data, axis=1),
                                                            nan=0.0, posinf=0.0, neginf=0.0)
                                    if len(samples):
                                        if now - cursor > buffer_seconds + 0.5:
                                            cursor = now - len(samples) / rate
                                        packets.put((source, cursor, samples.copy()))
                                        cursor += len(samples) / rate
                                        stop_event.wait(max(0, cursor - time.monotonic()))
                                        with state_lock:
                                            states[source].update(last=now, active=True,
                                                level=float(np.sqrt(np.mean(samples ** 2))))
                                            states[source]["frames"] += len(samples)
                                            states[source]["peak"] = max(states[source]["peak"], float(np.max(np.abs(samples))))
                                        if first:
                                            print(f"✅ Recibiendo audio de {labels[source]} (puede ser silencio)")
                                            first = False
                                        failures = 0
                                    if now >= check_at:
                                        check_at = now + 2
                                        latest = current_endpoint_id(
                                            sc, source, microphone_name, speaker_name)
                                        if latest is not None and latest != preferred:
                                            print(f"🔄 Cambió el dispositivo de {labels[source]} "
                                                  f"(nuevo id={latest}); se reabre")
                                            preferred = latest
                                            failed_devices.clear()
                                            reopened = True
                                            break
                                        if latest is not None:
                                            preferred = latest
                            if reopened:
                                break
                            if source == "microphone" and not stop_event.is_set():
                                # A healthy fallback stays selected; don't churn back to
                                # a headset endpoint that already failed to open.
                                break
                        except Exception as error:
                            detail = f"{type(error).__name__}: {error!r}"
                            print(f"⚠️ No se pudo abrir {labels[source]} '{device.name}': {detail}")
                            failed_devices[device.id] = (
                                time.monotonic() + DEVICE_RETRY_PENALTY_SECONDS)
                            with state_lock:
                                states[source]["active"] = False
                            if source != "microphone":
                                failures += 1
                                stop_event.wait(min(2 ** min(failures, 4), 5))
                                backed_off = True
                                break
                    if reopened or (opened and not backed_off):
                        continue
                    if backed_off:
                        continue
                    failures += 1
                    delay = min(2 ** min(failures, 4), 5)
                    print(f"⚠️ No se pudo abrir {labels[source]}; nueva búsqueda en {delay}s")
                    stop_event.wait(delay)
        except Exception as error:
            error_queue.put(RuntimeError(f"Captura {labels[source]}: {error}"))

    warnings.showwarning = report_warning
    workers = [threading.Thread(target=reader, args=(source, generations[source]),
                                name=f"wasapi-{source}", daemon=True) for source in labels]
    threads = list(workers)
    timelines = {source: Timeline(rate) for source in labels}
    frames = rate // 20
    step = frames / rate
    jitter = buffer_seconds + 0.2
    next_start = time.monotonic()
    next_report = next_start + 15
    started_at = next_start
    missing = {source: 0 for source in labels}

    def emit_until(deadline):
        nonlocal next_start
        while next_start + step <= deadline:
            mic, mic_count = timelines["microphone"].read(next_start, frames)
            system, system_count = timelines["system"].read(next_start, frames)
            missing["microphone"] += frames - mic_count
            missing["system"] += frames - system_count
            if mic_count or system_count:
                output_queue.put((next_start, ((mic + system) * 0.5).reshape(-1, 1)))
            next_start += step

    def drain():
        while True:
            try:
                source, start, samples = packets.get_nowait()
                timelines[source].append(start, samples)
            except queue.Empty:
                break

    try:
        for worker in workers:
            worker.start()
        print("🛡️ WASAPI: fuentes independientes, modo compartido, bloques de 50 ms")
        while not stop_event.wait(0.02):
            if not any(worker.is_alive() for worker in threads):
                raise NoAudioSourcesError(
                    "Ninguna fuente WASAPI pudo iniciar; revisa los errores de captura")
            drain()
            now = time.monotonic()
            emit_until(now - jitter)
            restarted = []
            with state_lock:
                any_audio = any(state["frames"] for state in states.values())
                for source, state in states.items():
                    # A controller call that never returns cannot be interrupted,
                    # so a fresh worker takes over and the old one is abandoned.
                    if (state["active"] and state["frames"]
                            and now - state["last"] > SOURCE_STALL_SECONDS):
                        generations[source] += 1
                        state["active"] = False
                        state["last"] = now
                        restarted.append(source)
            for source in restarted:
                print(f"🔁 {labels[source]} dejó de entregar audio; se reabre la captura")
                worker = threading.Thread(
                    target=reader, args=(source, generations[source]),
                    name=f"wasapi-{source}", daemon=True)
                threads.append(worker)
                worker.start()
            if not any_audio and now - started_at > grace:
                raise NoAudioSourcesError(
                    "Ninguna fuente WASAPI entregó audio; revisa los dispositivos y "
                    "los permisos de micrófono")
            if now >= next_report:
                with state_lock:
                    snapshot = {source: dict(state) for source, state in states.items()}
                    for state in states.values():
                        state["gaps"] = 0
                        state["peak"] = 0.0
                for source, state in snapshot.items():
                    age = now - state["last"]
                    level = state["level"]
                    status = "sin muestras" if age > 3 else (
                        "silencio/nivel bajo" if level is None or level < 0.001 else "audio presente")
                    print(f"📊 {labels[source]} ({state['device'] or 'sin dispositivo'}): {status}; discontinuidades={state['gaps']}; "
                          f"RMS={level or 0:.6f}; pico={state['peak']:.6f}; "
                          f"recibido={state['frames'] / rate:.1f}s; huecos={missing[source] / rate:.1f}s/15s")
                    if age > 3 and state["active"]:
                        print(f"⚠️ {labels[source]} sin entregar datos; comprueba la conexión RDP")
                    missing[source] = 0
                next_report = now + 15
    finally:
        # The caller owns `stop_event`: a failed source must not end the meeting.
        deadline = time.monotonic() + 3
        for worker in threads:
            worker.join(timeout=max(0, deadline - time.monotonic()))
        drain()
        ends = [start + len(samples) / rate for timeline in timelines.values()
                for start, samples in timeline.chunks]
        # Include a partial last window, padded with silence.
        if ends:
            emit_until(min(max(ends), time.monotonic()) + step)
        for worker in threads:
            if worker.is_alive():
                print(f"⚠️ {worker.name} sigue bloqueado en el controlador; guardando audio disponible")
        if warnings.showwarning is report_warning:
            warnings.showwarning = original_warning
        with output_queue.mutex:
            pending = sum(len(packet[1]) for packet in output_queue.queue) / rate
        print(f"📊 Captura cerrada: audio pendiente en cola={pending:.1f}s")


def unique_names(devices):
    """Stripped device names in first-seen order, without duplicates or blanks."""
    names = []
    for device in devices:
        name = str(device.name).strip()
        if name and name not in names:
            names.append(name)
    return names


def list_devices():
    """Return device names as JSON-ready data; never opens an audio device."""
    try:
        import soundcard as sc

        # Keep SoundCard diagnostics off stdout: stdout carries only the JSON line.
        with contextlib.redirect_stdout(sys.stderr):
            microphones = unique_names(sc.all_microphones(include_loopback=False))
            speakers = unique_names(sc.all_speakers())
    except Exception as error:
        message = str(error) or type(error).__name__
        print(f"⚠️ No se pudieron listar dispositivos de audio: {message}", file=sys.stderr)
        return {"microphones": [], "speakers": [], "error": message}
    return {"microphones": microphones, "speakers": speakers}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prueba de fuentes WASAPI sin cargar Whisper")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true",
                      help="captura 30 s de micrófono y loopback para comprobar los picos")
    mode.add_argument("--list-devices", action="store_true",
                      help="imprime en JSON los micrófonos y altavoces disponibles")
    args = parser.parse_args(argv)

    if args.list_devices:
        # ASCII-escaped so a non-UTF-8 Windows pipe cannot break the single JSON line.
        print(json.dumps(list_devices()))
        return 0

    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
    print("Primeros 15s: habla por el micrófono. Siguientes 15s: reproduce una frase en Windows.")
    print("Comprueba el pico de cada fuente. Esta prueba no guarda audio ni genera una nota.")
    stop = threading.Event()
    timer = threading.Timer(31, stop.set)
    timer.start()
    errors = queue.Queue()
    try:
        capture(queue.Queue(), stop, errors,
                microphone_name=os.getenv("WINDOWS_MICROPHONE", ""),
                speaker_name=os.getenv("WINDOWS_SPEAKER", ""))
    except KeyboardInterrupt:
        stop.set()
    finally:
        timer.cancel()
    while not errors.empty():
        print(f"❌ {errors.get()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

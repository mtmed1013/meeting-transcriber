import ast
import contextlib
import io
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import types
from datetime import datetime, timedelta
import unittest
from unittest.mock import patch

import numpy as np

import windows_audio


class WindowsAudioTests(unittest.TestCase):
    def test_timeline_preserves_other_source_and_partial_tail(self):
        timeline = windows_audio.Timeline(100)
        timeline.append(1.02, np.ones(3, dtype=np.float32))
        data, covered = timeline.read(1.0, 4)
        np.testing.assert_array_equal(data, [0, 0, 1, 1])
        self.assertEqual(covered, 2)
        data, covered = timeline.read(1.04, 4)
        np.testing.assert_array_equal(data, [1, 0, 0, 0])
        self.assertEqual(covered, 1)

    def test_loopback_uses_id_not_duplicate_name(self):
        calls = []
        sc = types.SimpleNamespace(
            default_speaker=lambda: types.SimpleNamespace(id="render-id", name="Audio remoto"),
            get_microphone=lambda **kw: (calls.append(kw) or types.SimpleNamespace(isloopback=True)))
        windows_audio.select_device(sc, "system", "", "")
        self.assertEqual(calls, [{"id": "render-id", "include_loopback": True}])

    def test_missing_microphone_does_not_block_loopback(self):
        stop = threading.Event()
        output, errors = queue.Queue(), queue.Queue()

        class Recorder:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def record(self, numframes):
                # Simulate a remote endpoint returning synthetic blocks instantly.
                return np.ones((numframes, 2), dtype=np.float32)

        device = types.SimpleNamespace(id="speaker", name="Audio remoto", isloopback=True,
                                       recorder=lambda **kw: Recorder())

        def no_microphone():
            raise RuntimeError("RDP microphone disconnected")

        sc = types.SimpleNamespace(default_microphone=no_microphone,
                                   default_speaker=lambda: device,
                                   get_microphone=lambda **kw: device)
        with patch.dict(sys.modules, soundcard=sc), \
                patch.object(windows_audio, "com_thread", contextlib.nullcontext), \
                contextlib.redirect_stdout(io.StringIO()):
            worker = threading.Thread(target=windows_audio.capture,
                args=(output, stop, errors), kwargs={"rate": 1000, "buffer_seconds": 0.1})
            worker.start()
            time.sleep(0.7)
            stop.set()
            worker.join(4)
        self.assertFalse(worker.is_alive())
        self.assertTrue(errors.empty())
        self.assertGreater(output.qsize(), 0)
        self.assertTrue(any(np.max(chunk[1]) > 0 for chunk in list(output.queue)))
        self.assertLessEqual(sum(len(chunk[1]) for chunk in list(output.queue)), 1000)

    def test_fixed_batches_and_final_queue_are_consumed(self):
        # Extract only the loop: avoid loading/downloading Whisper during tests.
        tree = ast.parse(Path("meeting_transcriber.py").read_text())
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "windows_transcriber_loop")
        chunks = queue.Queue()
        for count in (8, 17, 9):
            chunks.put(np.ones((count, 1)))
        done = threading.Event()
        done.set()
        saved = []
        namespace = dict(queue=queue, time=time, datetime=datetime, timedelta=timedelta,
                         audio_queue=chunks, SAMPLE_RATE=1, BLOCK_SECONDS=10,
                         transcriber=types.SimpleNamespace(name="Test engine"),
                         flush_buffer=lambda buffer, path, stamp=None: saved.append(sum(len(x) for x in buffer)))
        exec(compile(ast.Module(body=[function], type_ignores=[]), "loop", "exec"), namespace)
        with contextlib.redirect_stdout(io.StringIO()):
            namespace["windows_transcriber_loop"]("note", done)
        self.assertEqual(saved, [10, 10, 10, 4])
        self.assertTrue(chunks.empty())

    def test_source_recovers_after_transient_rdp_error(self):
        stop = threading.Event()
        output, errors = queue.Queue(), queue.Queue()
        attempts = []

        class Recorder:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def record(self, numframes):
                time.sleep(0.05)
                return np.ones((numframes, 2), dtype=np.float32)

        device = types.SimpleNamespace(id="render", name="Audio remoto", isloopback=True,
                                       recorder=lambda **kw: Recorder())

        def microphone():
            attempts.append(True)
            if len(attempts) == 1:
                raise RuntimeError("RDP reconnecting")
            return device

        sc = types.SimpleNamespace(default_microphone=microphone,
                                   default_speaker=lambda: device,
                                   get_microphone=lambda **kw: device)
        with patch.dict(sys.modules, soundcard=sc), \
                patch.object(windows_audio, "com_thread", contextlib.nullcontext), \
                contextlib.redirect_stdout(io.StringIO()):
            worker = threading.Thread(target=windows_audio.capture,
                args=(output, stop, errors), kwargs={"rate": 1000, "buffer_seconds": 0.1})
            worker.start()
            time.sleep(2.7)
            stop.set()
            worker.join(4)
        self.assertFalse(worker.is_alive())
        self.assertTrue(errors.empty())
        self.assertGreaterEqual(len(attempts), 2)
        # The two sources are averaged, so a unity signal from one source is
        # expected to peak at 0.5 when the other source is silent.
        self.assertTrue(any(np.max(chunk[1]) > 0.4 for chunk in list(output.queue)))


class WindowsAudioResilienceTests(unittest.TestCase):
    """A microphone swap must never end the session or the call capture."""

    @staticmethod
    def recorder_factory(opened, samples=0.8):
        class Recorder:
            def __init__(self, device):
                self.device = device

            def __enter__(self):
                opened.append(self.device.id)
                return self

            def __exit__(self, *args):
                return False

            def record(self, numframes):
                time.sleep(0.01)
                return np.full((numframes, 2), samples, dtype=np.float32)

        return Recorder

    def test_swapping_the_default_microphone_reopens_it_and_keeps_system_audio(self):
        stop = threading.Event()
        output, errors = queue.Queue(), queue.Queue()
        opened = []
        started = time.monotonic()
        Recorder = self.recorder_factory(opened)

        def microphone(first, second):
            def device(identifier):
                return types.SimpleNamespace(
                    id=identifier, name=f"Mic {identifier}", isloopback=False,
                    recorder=lambda **kw: Recorder(types.SimpleNamespace(id=identifier)))
            return device(first), device(second)

        first, second = microphone("A", "B")

        def default_microphone():
            return first if time.monotonic() - started < 1.5 else second

        speaker = types.SimpleNamespace(
            id="speaker", name="Audio remoto", isloopback=True,
            recorder=lambda **kw: Recorder(types.SimpleNamespace(id="speaker")))

        sc = types.SimpleNamespace(
            default_microphone=default_microphone,
            default_speaker=lambda: speaker,
            get_microphone=lambda **kw: speaker,
            all_microphones=lambda include_loopback=False: [first, second])

        with patch.dict(sys.modules, soundcard=sc), \
                patch.object(windows_audio, "com_thread", contextlib.nullcontext), \
                contextlib.redirect_stdout(io.StringIO()):
            worker = threading.Thread(target=windows_audio.capture,
                args=(output, stop, errors), kwargs={"rate": 1000, "buffer_seconds": 0.1})
            worker.start()
            time.sleep(3.2)
            stop.set()
            worker.join(5)

        self.assertFalse(worker.is_alive())
        self.assertTrue(errors.empty())
        self.assertIn("A", opened)
        # The new default input is followed instead of staying on the old one.
        self.assertIn("B", opened)
        self.assertGreater(opened.count("speaker"), 0)
        audio = list(output.queue)
        after_swap = [chunk for chunk in audio if chunk[0] >= started + 1.5]
        self.assertTrue(after_swap, "the call audio stopped after the microphone swap")

    def test_a_returning_microphone_is_retried_before_the_penalty_expires(self):
        stop = threading.Event()
        output, errors = queue.Queue(), queue.Queue()
        opened = []
        started = time.monotonic()
        Recorder = self.recorder_factory(opened)

        def microphone(identifier):
            return types.SimpleNamespace(
                id=identifier, name=f"Mic {identifier}", isloopback=False,
                recorder=lambda **kw: Recorder(types.SimpleNamespace(id=identifier)))

        micro = microphone("M1")
        broken = {True}

        def refusing_recorder(**kwargs):
            if broken:
                raise RuntimeError("AUDCLNT_E_DEVICE_INVALIDATED")
            return Recorder(types.SimpleNamespace(id="M1"))

        micro.recorder = refusing_recorder

        def all_microphones(include_loopback=False):
            # The endpoint disappears while it is blacklisted, then comes back.
            elapsed = time.monotonic() - started
            return [] if 0.3 <= elapsed < 3.0 else [micro]

        speaker = types.SimpleNamespace(
            id="speaker", name="Audio remoto", isloopback=True,
            recorder=lambda **kw: Recorder(types.SimpleNamespace(id="speaker")))

        sc = types.SimpleNamespace(
            default_microphone=lambda: (_ for _ in ()).throw(RuntimeError("no default")),
            default_speaker=lambda: speaker,
            get_microphone=lambda **kw: speaker,
            all_microphones=all_microphones)

        def record_successfully(**kwargs):
            broken.clear()
            return Recorder(types.SimpleNamespace(id="M1"))

        micro.recorder = refusing_recorder
        with patch.dict(sys.modules, soundcard=sc), \
                patch.object(windows_audio, "com_thread", contextlib.nullcontext), \
                patch.object(windows_audio, "DEVICE_RETRY_PENALTY_SECONDS", 60.0), \
                contextlib.redirect_stdout(io.StringIO()):
            worker = threading.Thread(target=windows_audio.capture,
                args=(output, stop, errors), kwargs={"rate": 1000, "buffer_seconds": 0.1})
            worker.start()
            time.sleep(0.6)
            micro.recorder = record_successfully
            time.sleep(8.0)
            stop.set()
            worker.join(5)

        self.assertFalse(worker.is_alive())
        self.assertTrue(errors.empty())
        self.assertIn("M1", opened)

    def test_no_audio_from_any_source_is_the_only_fatal_case(self):
        stop = threading.Event()
        output, errors = queue.Queue(), queue.Queue()

        class Broken:
            def __enter__(self):
                raise RuntimeError("AUDCLNT_E_ENDPOINT_CREATE_FAILED")

            def __exit__(self, *args):
                return False

        def broken_device(identifier):
            return types.SimpleNamespace(
                id=identifier, name=identifier, isloopback=identifier == "speaker",
                recorder=lambda **kw: Broken())

        speaker, micro = broken_device("speaker"), broken_device("mic")
        sc = types.SimpleNamespace(
            default_microphone=lambda: micro,
            default_speaker=lambda: speaker,
            get_microphone=lambda **kw: speaker,
            all_microphones=lambda include_loopback=False: [micro])

        with patch.dict(sys.modules, soundcard=sc), \
                patch.object(windows_audio, "com_thread", contextlib.nullcontext), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(windows_audio.NoAudioSourcesError):
                windows_audio.capture(output, stop, errors, rate=1000,
                                      buffer_seconds=0.1, startup_grace_seconds=0.5)
        self.assertEqual(output.qsize(), 0)

    def test_a_missing_microphone_never_raises_while_the_call_keeps_recording(self):
        stop = threading.Event()
        output, errors = queue.Queue(), queue.Queue()

        class Recorder:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def record(self, numframes):
                time.sleep(0.01)
                return np.full((numframes, 2), 0.5, dtype=np.float32)

        speaker = types.SimpleNamespace(
            id="speaker", name="Audio remoto", isloopback=True,
            recorder=lambda **kw: Recorder())

        def no_microphone():
            raise RuntimeError("no microphone endpoint")

        sc = types.SimpleNamespace(
            default_microphone=no_microphone,
            default_speaker=lambda: speaker,
            get_microphone=lambda **kw: speaker,
            all_microphones=lambda include_loopback=False: [])

        captured = {}

        def run():
            try:
                windows_audio.capture(output, stop, errors, rate=1000,
                                      buffer_seconds=0.1, startup_grace_seconds=0.2)
            except BaseException as error:  # noqa: BLE001 - the test asserts no raise
                captured["error"] = error

        with patch.dict(sys.modules, soundcard=sc), \
                patch.object(windows_audio, "com_thread", contextlib.nullcontext), \
                contextlib.redirect_stdout(io.StringIO()):
            worker = threading.Thread(target=run)
            worker.start()
            time.sleep(1.0)
            stop.set()
            worker.join(5)

        self.assertNotIn("error", captured)
        self.assertTrue(errors.empty())
        self.assertGreater(output.qsize(), 0)



class WindowsCaptureThreadTests(unittest.TestCase):
    """The capture thread retries transient failures instead of ending the meeting."""

    @classmethod
    def setUpClass(cls):
        tree = ast.parse(Path("meeting_transcriber.py").read_text(encoding="utf-8"))
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef)
                        and node.name == "windows_audio_capture")
        cls.function = function

    def run_capture(self, capture_side_effect):
        fake = types.SimpleNamespace(
            NoAudioSourcesError=windows_audio.NoAudioSourcesError,
            capture=capture_side_effect)
        namespace = {
            "audio_queue": queue.Queue(),
            "SAMPLE_RATE": 16_000,
            "WINDOWS_MICROPHONE": "",
            "WINDOWS_SPEAKER": "",
            "WINDOWS_BUFFER_SECONDS": 1.0,
        }
        exec(
            compile(ast.Module(body=[self.function], type_ignores=[]),
                    "windows-capture", "exec"),
            namespace,
        )
        stop_event = threading.Event()
        capture_done = threading.Event()
        errors = queue.Queue()
        with patch.dict(sys.modules, windows_audio=fake), \
                contextlib.redirect_stdout(io.StringIO()):
            threaded = threading.Thread(
                target=namespace["windows_audio_capture"],
                args=(stop_event, errors, capture_done),
                daemon=True,
            )
            threaded.start()
            threaded.join(6)
            if threaded.is_alive():
                stop_event.set()
                threaded.join(2)
        return stop_event, capture_done, errors, threaded

    def test_a_transient_failure_is_retried_and_never_stops_the_session(self):
        attempts = []

        def capture(*args, **kwargs):
            attempts.append(time.monotonic())
            if len(attempts) == 1:
                raise RuntimeError("AUDCLNT_E_DEVICE_INVALIDATED")
            return None

        stop_event, capture_done, errors, threaded = self.run_capture(capture)
        self.assertFalse(threaded.is_alive())
        self.assertGreaterEqual(len(attempts), 2)
        self.assertFalse(stop_event.is_set())
        self.assertTrue(capture_done.is_set())
        self.assertTrue(errors.empty())

    def test_no_audio_from_any_source_stops_the_session_with_the_real_cause(self):
        def capture(*args, **kwargs):
            raise windows_audio.NoAudioSourcesError("sin dispositivos")

        stop_event, capture_done, errors, threaded = self.run_capture(capture)
        self.assertFalse(threaded.is_alive())
        self.assertTrue(stop_event.is_set())
        self.assertTrue(capture_done.is_set())
        self.assertEqual(str(errors.get_nowait()), "sin dispositivos")


class ListDevicesTests(unittest.TestCase):
    @staticmethod
    def device(name, kind):
        def refuse_to_open(**kwargs):
            raise AssertionError(f"--list-devices must not open audio ({kind} {name!r})")
        return types.SimpleNamespace(id=f"{kind}:{name}", name=name, isloopback=False,
                                     recorder=refuse_to_open)

    def run_main(self, argv, sc):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(sys.modules, soundcard=sc), \
                patch.object(windows_audio, "com_thread", contextlib.nullcontext), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = windows_audio.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_list_devices_prints_one_json_line_deduplicated_and_stripped(self):
        calls = []

        def all_microphones(include_loopback=True):
            calls.append(include_loopback)
            print("ruido de SoundCard")  # stray stdout must be diverted to stderr
            return [self.device("  Micrófono A  ", "mic"), self.device("Micrófono A", "mic"),
                    self.device("Micrófono B", "mic")]

        sc = types.SimpleNamespace(
            all_microphones=all_microphones,
            all_speakers=lambda: [self.device("Altavoz 1", "spk"), self.device("Altavoz 1 ", "spk"),
                                  self.device("Altavoz 2", "spk")])
        code, stdout, _ = self.run_main(["--list-devices"], sc)
        self.assertEqual(code, 0)
        self.assertEqual(len(stdout.splitlines()), 1)
        self.assertEqual(json.loads(stdout), {"microphones": ["Micrófono A", "Micrófono B"],
                                             "speakers": ["Altavoz 1", "Altavoz 2"]})
        self.assertEqual(calls, [False])

    def test_list_devices_reports_soundcard_failure_as_empty_lists_and_exit_zero(self):
        def all_microphones(include_loopback=True):
            raise RuntimeError("RDP sin dispositivos de audio")

        sc = types.SimpleNamespace(all_microphones=all_microphones,
                                   all_speakers=lambda: [self.device("Altavoz 1", "spk")])
        code, stdout, stderr = self.run_main(["--list-devices"], sc)
        self.assertEqual(code, 0)
        self.assertEqual(len(stdout.splitlines()), 1)
        self.assertEqual(json.loads(stdout), {"microphones": [], "speakers": [],
                                             "error": "RDP sin dispositivos de audio"})
        self.assertIn("RDP sin dispositivos de audio", stderr)

    def test_list_devices_reports_missing_soundcard_as_error_json_and_exit_zero(self):
        code, stdout, stderr = self.run_main(["--list-devices"], None)
        self.assertEqual(code, 0)
        report = json.loads(stdout)
        self.assertEqual(report["microphones"], [])
        self.assertEqual(report["speakers"], [])
        self.assertTrue(report["error"])
        self.assertIn("soundcard", stderr.lower() + report["error"].lower())

    def test_check_still_captures_with_configured_device_names(self):
        sc = types.SimpleNamespace(all_microphones=lambda include_loopback=True: [],
                                   all_speakers=lambda: [])
        with patch.object(windows_audio, "capture") as capture, \
                patch.dict(os.environ, {"WINDOWS_MICROPHONE": "Mic X", "WINDOWS_SPEAKER": "Alt Y"}), \
                patch.dict(sys.modules, soundcard=sc), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = windows_audio.main(["--check"])
        self.assertEqual(code, 0)
        capture.assert_called_once()
        self.assertEqual(capture.call_args.kwargs, {"microphone_name": "Mic X", "speaker_name": "Alt Y"})

    def test_check_and_list_devices_require_exactly_one_mode(self):
        sc = types.SimpleNamespace(all_microphones=lambda include_loopback=True: [],
                                   all_speakers=lambda: [])
        for argv in ([], ["--check", "--list-devices"]):
            with self.subTest(argv=argv), patch.object(windows_audio, "capture") as capture, \
                    patch.dict(sys.modules, soundcard=sc), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    windows_audio.main(argv)
                self.assertEqual(raised.exception.code, 2)
                capture.assert_not_called()


if __name__ == "__main__":
    unittest.main()

import ast
import contextlib
import io
import os
import queue
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import transcription_engines as engines


class TranscriptionEngineTests(unittest.TestCase):
    def test_auto_selects_platform_defaults(self):
        self.assertEqual(
            engines.resolve_engine("auto", system="Windows", machine="AMD64"),
            "qwen3_asr",
        )
        self.assertEqual(
            engines.resolve_engine("auto", system="win32", machine="x86_64"),
            "qwen3_asr",
        )
        self.assertEqual(
            engines.resolve_engine("auto", system="Darwin", machine="arm64"),
            "whistle",
        )
        self.assertEqual(
            engines.resolve_engine("auto", system="Darwin", machine="x86_64"),
            "whisper",
        )

    def test_explicit_qwen3_asr_is_rejected_off_windows_x64_and_invalid_names_list_it(self):
        self.assertEqual(
            engines.resolve_engine("qwen3_asr", system="Windows", machine="AMD64"),
            "qwen3_asr",
        )
        with self.assertRaisesRegex(RuntimeError, "Qwen3-ASR local está disponible en Windows x64."):
            engines.resolve_engine("qwen3_asr", system="Darwin", machine="arm64")
        with self.assertRaisesRegex(
            ValueError,
            "TRANSCRIPTION_ENGINE debe ser auto, whisper, whistle o qwen3_asr.",
        ):
            engines.resolve_engine("vosk", system="Windows", machine="AMD64")

    def test_removed_engines_are_rejected_and_whistle_requires_supported_architecture(self):
        with self.assertRaisesRegex(RuntimeError, "Windows x64 y macOS Apple Silicon"):
            engines.resolve_engine("whistle", system="Darwin", machine="x86_64")
        for removed_engine in ("canary", "nemotron"):
            with self.subTest(engine=removed_engine), self.assertRaises(ValueError):
                engines.resolve_engine(removed_engine, system="Darwin", machine="arm64")

    def test_factory_uses_qwen_on_windows_whistle_on_macos_and_small_whisper_on_intel(self):
        with patch.object(engines, "Qwen3AsrTranscriber", return_value="qwen") as qwen:
            self.assertEqual(
                engines.create_transcriber(
                    "auto", system="Windows", machine="AMD64"
                ),
                "qwen",
            )
            qwen.assert_called_once_with(language="es")

        with patch.object(engines, "WhistleTranscriber", return_value="whistle") as whistle:
            self.assertEqual(
                engines.create_transcriber(
                    "auto", system="Darwin", machine="arm64"
                ),
                "whistle",
            )
            whistle.assert_called_once_with(language="es")

        with patch.object(engines, "WhistleTranscriber", return_value="whistle") as whistle:
            self.assertEqual(
                engines.create_transcriber(
                    "auto", system="Darwin", machine="arm64"
                ),
                "whistle",
            )
            whistle.assert_called_once_with(language="es")

        with patch.object(engines, "WhisperTranscriber", return_value="whisper") as whisper:
            self.assertEqual(
                engines.create_transcriber(
                    "auto", system="Darwin", machine="x86_64"
                ),
                "whisper",
            )
            whisper.assert_called_once_with(
                "small", language="es", vad_filter=True, beam_size=5, windows=False,
            )

        with patch.object(engines, "WhisperTranscriber", return_value="whisper") as whisper:
            self.assertEqual(
                engines.create_transcriber(
                    "whisper",
                    system="Windows",
                    machine="AMD64",
                    windows_whisper_model="small",
                ),
                "whisper",
            )
            whisper.assert_called_once_with(
                "small", language="es", vad_filter=True, beam_size=5, windows=True,
            )

    def test_macos_auto_falls_back_to_small_only_when_whistle_fails_to_load(self):
        with patch.object(
            engines, "WhistleTranscriber", side_effect=RuntimeError("runtime unavailable")
        ), patch.object(engines, "WhisperTranscriber", return_value="whisper") as whisper:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                result = engines.create_transcriber(
                    "auto", system="Darwin", machine="arm64"
                )

        self.assertEqual(result, "whisper")
        whisper.assert_called_once_with(
            "small", language="es", vad_filter=True, beam_size=5, windows=False,
        )
        self.assertIn("Intentando respaldo Whisper small", output.getvalue())

    def test_explicit_whistle_does_not_silently_fall_back(self):
        with patch.object(
            engines, "WhistleTranscriber", side_effect=RuntimeError("runtime unavailable")
        ), patch.object(engines, "WhisperTranscriber") as whisper:
            with self.assertRaisesRegex(RuntimeError, "runtime unavailable"):
                engines.create_transcriber(
                    "whistle", system="Darwin", machine="arm64"
                )
        whisper.assert_not_called()

    def test_whistle_uses_local_weights_and_disables_network_telemetry(self):
        calls = {}

        class FakeWhistle:
            def __init__(self, *, weights):
                calls["weights"] = weights

            def transcribe(self, samples, *, language):
                calls["audio"] = samples
                calls["language"] = language
                return {"text": "texto local"}

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "whistle.cact"
            model_path.write_bytes(b"local-model-fixture")
            fake_needle = types.SimpleNamespace(Whistle=FakeWhistle)
            with patch.dict(sys.modules, {"needle": fake_needle}), patch.dict(
                os.environ,
                {"NEEDLE_TELEMETRY": "1", "DO_NOT_TRACK": "0", "HF_HUB_OFFLINE": "0"},
            ):
                engine = engines.WhistleTranscriber(model_path, language="es")
                text = engine.transcribe(np.array([[0.1], [0.2]], dtype=np.float64))
                telemetry = os.environ["NEEDLE_TELEMETRY"]
                offline = os.environ["HF_HUB_OFFLINE"]

        self.assertEqual(text, "texto local")
        self.assertEqual(calls["weights"], str(model_path))
        self.assertEqual(calls["language"], "es")
        self.assertEqual(calls["audio"].dtype, np.float32)
        self.assertEqual(calls["audio"].ndim, 1)
        self.assertEqual(telemetry, "0")
        self.assertEqual(offline, "1")

    def _write_qwen_bundle(self, directory):
        root = Path(directory)
        (root / "tokenizer").mkdir(parents=True, exist_ok=True)
        for relative in engines.QWEN3_ASR_FILES:
            (root / relative).write_bytes(b"fixture")
        return root

    def _fake_sherpa(self, calls, text=" texto qwen "):
        class FakeStream:
            def __init__(self):
                self.result = types.SimpleNamespace(text=text)

            def set_option(self, name, value):
                calls.setdefault("options", []).append((name, value))

            def accept_waveform(self, sample_rate, samples):
                calls["sample_rate"] = sample_rate
                calls["audio"] = samples

        class FakeRecognizer:
            @classmethod
            def from_qwen3_asr(cls, **kwargs):
                calls["factory"] = kwargs
                return cls()

            def create_stream(self):
                return FakeStream()

            def decode_stream(self, stream):
                calls["decoded"] = True

        return types.SimpleNamespace(OfflineRecognizer=FakeRecognizer)

    def test_qwen_transcriber_passes_bundle_paths_and_sets_spanish(self):
        calls = {}
        with tempfile.TemporaryDirectory() as directory:
            root = self._write_qwen_bundle(directory)
            with patch.dict(sys.modules, {"sherpa_onnx": self._fake_sherpa(calls)}):
                engine = engines.Qwen3AsrTranscriber(root, language="es", threads=2)
                text = engine.transcribe(np.array([[0.1], [0.2]], dtype=np.float64))

        factory = calls["factory"]
        self.assertEqual(factory["conv_frontend"], str(root / "conv_frontend.onnx"))
        self.assertEqual(factory["encoder"], str(root / "encoder.int8.onnx"))
        self.assertEqual(factory["decoder"], str(root / "decoder.int8.onnx"))
        self.assertEqual(factory["tokenizer"], str(root / "tokenizer"))
        self.assertEqual(factory["num_threads"], 2)
        self.assertEqual(factory["sample_rate"], engines.SAMPLE_RATE)
        self.assertEqual(factory["feature_dim"], 128)
        self.assertEqual(factory["provider"], "cpu")
        self.assertEqual(factory["max_total_len"], 1024)
        self.assertEqual(factory["max_new_tokens"], 256)
        self.assertEqual(calls["options"], [("language", "Spanish")])
        self.assertEqual(calls["sample_rate"], engines.SAMPLE_RATE)
        self.assertEqual(calls["audio"].dtype, np.float32)
        self.assertEqual(text, "texto qwen")
        self.assertEqual(engines.Qwen3AsrTranscriber.name, "Qwen3-ASR 0.6B")

    def test_qwen_transcriber_sets_no_language_when_autodetecting(self):
        calls = {}
        with tempfile.TemporaryDirectory() as directory:
            root = self._write_qwen_bundle(directory)
            with patch.dict(sys.modules, {"sherpa_onnx": self._fake_sherpa(calls)}):
                engine = engines.Qwen3AsrTranscriber(root, language=None)
                engine.transcribe(np.ones(4, dtype=np.float32))
        self.assertNotIn("options", calls)
        self.assertTrue(calls["decoded"])

    def test_qwen_transcriber_reports_the_first_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._write_qwen_bundle(directory)
            (root / "decoder.int8.onnx").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "decoder.int8.onnx"):
                engines.Qwen3AsrTranscriber(root, language="es")

    def test_qwen_transcriber_reports_missing_sherpa_onnx(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._write_qwen_bundle(directory)
            with patch.dict(sys.modules, {"sherpa_onnx": None}):
                with self.assertRaisesRegex(RuntimeError, "No está instalado sherpa-onnx"):
                    engines.Qwen3AsrTranscriber(root, language="es")

    def test_windows_auto_falls_back_to_whisper_when_qwen_files_are_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"MT_MODELS_DIR": directory}), patch.object(
                engines, "WhisperTranscriber", return_value="whisper"
            ) as whisper, contextlib.redirect_stdout(io.StringIO()) as output:
                result = engines.create_transcriber(
                    "auto", system="Windows", machine="AMD64"
                )
        self.assertEqual(result, "whisper")
        whisper.assert_called_once_with(
            "small", language="es", vad_filter=True, beam_size=5, windows=True,
        )
        self.assertIn("Intentando respaldo Whisper small", output.getvalue())

    def test_explicit_qwen_does_not_fall_back(self):
        with patch.object(
            engines, "Qwen3AsrTranscriber", side_effect=FileNotFoundError("missing")
        ), patch.object(engines, "WhisperTranscriber") as whisper:
            with self.assertRaises(FileNotFoundError):
                engines.create_transcriber("qwen3_asr", system="Windows", machine="AMD64")
        whisper.assert_not_called()

    def test_whisper_retains_vad_beam_and_language_options(self):
        calls = {}

        class FakeWhisperModel:
            def __init__(self, model_name, **options):
                calls["model_name"] = model_name
                calls["model_options"] = options

            def transcribe(self, samples, **options):
                calls["audio"] = samples
                calls["transcribe_options"] = options
                return iter([types.SimpleNamespace(text=" texto ")]), object()

        fake_faster_whisper = types.SimpleNamespace(WhisperModel=FakeWhisperModel)
        with patch.dict(sys.modules, {"faster_whisper": fake_faster_whisper}):
            engine = engines.WhisperTranscriber(
                "small",
                language="es",
                vad_filter=True,
                beam_size=5,
                windows=False,
            )
            text = engine.transcribe(np.ones(5, dtype=np.float32))

        self.assertEqual(text, "texto")
        self.assertEqual(calls["model_name"], "small")
        self.assertEqual(calls["model_options"]["compute_type"], "int8")
        self.assertNotIn("cpu_threads", calls["model_options"])
        self.assertEqual(calls["transcribe_options"]["language"], "es")
        self.assertEqual(calls["transcribe_options"]["beam_size"], 5)
        self.assertEqual(calls["transcribe_options"]["vad_parameters"], {
            "min_silence_duration_ms": 300,
        })

    def test_macos_batches_audio_in_memory_and_flushes_partial_tail(self):
        source = Path("meeting_transcriber.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "transcriber_loop"
        )
        audio_queue = queue.Queue()
        audio_queue.put(np.ones((25, 1), dtype=np.float32))
        capture_done = threading.Event()
        capture_done.set()
        flushed = []
        namespace = {
            "queue": queue,
            "np": np,
            "os": types.SimpleNamespace(name="posix"),
            "audio_queue": audio_queue,
            "SAMPLE_RATE": 10,
            "BLOCK_SECONDS": 1,
            "transcriber": types.SimpleNamespace(name="Whisper small"),
            "flush_buffer": lambda chunks, path: flushed.append(
                sum(len(chunk) for chunk in chunks)
            ),
            "windows_transcriber_loop": lambda *args: self.fail(
                "macOS no debe usar el loop de Windows"
            ),
        }
        exec(
            compile(ast.Module(body=[function], type_ignores=[]), "macos-loop", "exec"),
            namespace,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            namespace["transcriber_loop"](
                "note.md",
                stop_event=threading.Event(),
                capture_done=capture_done,
            )

        self.assertEqual(flushed, [10, 10, 5])
        self.assertTrue(audio_queue.empty())


if __name__ == "__main__":
    unittest.main()

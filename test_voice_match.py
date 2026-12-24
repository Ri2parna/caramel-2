"""Voice match regression checks without model downloads."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch

import mlx.core as mx
import numpy as np

import caramel
import voice_match as vm


class MatchTests(unittest.TestCase):
    def test_words_first_then_similarity_then_stable_order(self):
        groups = [("one", ["a", "b", "c", "d"], None), ("two", ["e", "f"], 175)]
        with patch.object(vm, "speaker_encoder", return_value=Mock()), \
             patch.object(Path, "is_file", lambda p: p.name == "speaker.npy"), \
             patch.object(np, "load", return_value=np.ones(192)), \
             patch.object(vm.json, "load", return_value=groups), \
             patch.object(vm, "speech_recognizer", return_value=(Mock(), str.lower)), \
             patch.object(vm, "read_clip", side_effect=lambda name: name), \
             patch.object(vm, "score", side_effect=[(1, -.95), (0, -.52), (0, -.8), (0, -.8), (2, -.7), (1, -.5)]):
            self.assertEqual(vm._worker(), ["c", "f"])

    def test_pace_only_breaks_close_voice_matches_with_equal_errors(self):
        names = ["fast", "natural", "wrong", "different"]
        groups = [("one two three four five six", names, target) for target in (None, 180)]
        with patch.object(vm, "speaker_encoder", return_value=Mock()), \
             patch.object(Path, "is_file", lambda p: p.name == "speaker.npy"), \
             patch.object(np, "load", return_value=np.ones(192)), \
             patch.object(vm.json, "load", return_value=groups), \
             patch.object(vm, "speech_recognizer", return_value=(Mock(), str.lower)), \
             patch.object(vm, "read_clip", side_effect=lambda n: np.ones(vm.RATE * (1 if n == "fast" else 2))), \
             patch.object(vm, "score", side_effect=[(0, -.8), (0, -.79), (1, -.99), (0, -.76)] * 2):
            self.assertEqual(vm._worker(), ["fast", "natural"])

    def test_generation_failure_stops_preloaded_worker(self):
        worker = MagicMock()
        worker.__enter__.return_value = worker
        with patch.object(vm, "ready", return_value=True), \
             patch.object(vm.subprocess, "Popen", return_value=worker) as launch:
            def broken():
                launch.assert_called_once()
                yield "First", [np.sin(np.arange(48000) * .1).astype(np.float32)]
                raise ValueError("failed to generate")

            with self.assertRaisesRegex(ValueError, "failed to generate"):
                vm.select({"speaker": np.ones(192)}, broken(), 48000)
        worker.kill.assert_called_once()
        worker.__exit__.assert_called_once()

    def test_scoring_uses_private_copies_and_returns_native_audio(self):
        reference = np.sin(np.arange(24000) * .1).astype(np.float32)
        silent = np.zeros_like(reference)
        folder = None

        def check(tmp, jobs):
            nonlocal folder
            folder = tmp
            self.assertEqual(list(jobs), [("Hello", ["0-1.wav"], None), ("World", ["1-0.wav"], None)])
            self.assertEqual(np.load(tmp / "speaker.npy").shape, (192,))
            self.assertEqual(len(vm.read_clip(tmp / "0-1.wav")), 16000)
            return ["0-1.wav", "1-0.wav"]

        profile = {"speaker": np.ones(192, dtype=np.float32)}
        with patch.object(vm, "_run", side_effect=check):
            groups = [("Hello", [silent, reference]), ("World", [-reference])]
            a, b = vm.select(profile, groups, 24000)
            self.assertIs(a, reference)
            np.testing.assert_array_equal(b, -reference)
            self.assertFalse(folder.exists())
            with self.assertRaisesRegex(ValueError, "No usable"):
                vm.select(profile, [("Hello", [silent])], 24000)

    def test_optional_caramel_vector_validated(self):
        raw = {f"v.{k}": mx.zeros((layers, 1, 2, 4, 128), dtype=mx.bfloat16)
               for k, layers in (("bk",14), ("bv",14), ("rk",4), ("rv",4))}
        raw["v.vec"] = mx.ones(64)
        self.assertNotIn("speaker", caramel._validated_profile(raw, "v"))
        for invalid in (mx.zeros(192), mx.ones(64), mx.full((192,), float("nan"))):
            with self.assertRaisesRegex(ValueError, "matching vector"):
                caramel._validated_profile({**raw, "v.speaker":invalid}, "v")
        raw["v.speaker"] = mx.ones(192) / np.sqrt(192).item()
        self.assertEqual(caramel._validated_profile(raw, "v")["speaker"].shape, (192,))

    def test_caramel_skips_unfinished_takes_and_does_not_score_pauses(self):
        engine = caramel.CaramelEngine.__new__(caramel.CaramelEngine)
        engine.voices = {"test": {"speaker": np.ones(192)}}
        engine.refresh_voices = Mock()
        engine._patches_batch = Mock(return_value=[("a",False), ("b",True)])
        engine.vocoder = Mock()

        def select(profile, groups, rate, target):
            self.assertEqual(target, 175)
            self.assertEqual(list(groups), [("Hi there", ["b"])])
            return [np.zeros(48000)]

        with patch.object(vm, "ready", return_value=True), patch.object(caramel, "_master_audio", return_value="b"), \
             patch.object(vm, "select", side_effect=select), \
             TemporaryDirectory() as tmp, patch.object(caramel, "OUT_DIR", Path(tmp)):
            _, seconds, _ = engine.generate("Hi<p:200>there", voice="test", match=True)
            self.assertEqual(seconds, 1)
            engine.vocoder.decode.assert_called_once_with("b")
            with self.assertRaisesRegex(ValueError, "enabled"):
                engine.generate("Hi", voice="old", match=True)

"""Pace regression tests without model weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np

import caramel
import speech_pace as pace
import voice_match


class PaceTests(unittest.TestCase):
    def test_script_and_span_ignore_markers_and_edge_silence(self):
        words = pace.word_count("We'll go<p:500>when you’re ready.")
        self.assertEqual(words, 5)
        for rate in (16000, 48000):
            speech = np.ones(rate)
            quiet = np.zeros(rate)
            self.assertEqual(pace.estimate(words, np.concatenate([quiet, speech, quiet, speech, quiet]), rate), 100)
            self.assertIsNone(pace.estimate(words, quiet, rate))
            self.assertIsNone(pace.estimate(4, speech, rate))

    def test_reference_pace_and_fallbacks(self):
        words = "one two three four five six seven eight"
        audio = np.ones(16000 * 3)
        self.assertEqual(pace.reference_wpm(words, audio, 16000), 160)
        self.assertIsNone(pace.reference_wpm("one two", audio, 16000))
        self.assertIsNone(pace.reference_wpm(words, audio[:16000], 16000))
        with patch.object(voice_match, "ready", return_value=False):
            self.assertIsNone(voice_match.estimate_reference_pace(audio))
        self.assertEqual(pace.target_wpm("natural", {"wpm": 160}), 160)
        self.assertEqual(pace.target_wpm("natural", {}), 175)
        self.assertIsNone(pace.target_wpm("original", {"wpm": 160}))
        with self.assertRaises(ValueError):
            pace.target_wpm("invalid", {})

    def test_quality_speaker_and_stop_guards(self):
        ref = np.ones(64, dtype=np.float32)
        patches = np.tile(ref, (1, 4, 1))
        short = (patches, np.ones(48000 * 3), True)
        long = (patches, np.ones(48000 * 4), True)

        def pick(other=long, quality=1., target=150, words=10):
            return caramel._score_candidates([short, other], ref, scores=[1., quality], words=words, target=target)

        self.assertEqual(pick(), 1)
        self.assertEqual(pick(target=210), 0)
        self.assertEqual(pick(target=None), 0)
        self.assertEqual(pick(words=4), 0)
        self.assertEqual(pick(quality=.7), 0)
        self.assertEqual(pick((patches, long[1], False)), 0)
        self.assertEqual(pick((-patches, long[1], True)), 0)

    def test_relaxed_direction_preserves_tones_and_transcribed_prompts(self):
        engine = caramel.CaramelEngine.__new__(caramel.CaramelEngine)
        engine.voices = {"ref": {}, "prompt": {"prompt": object()}}
        script = "We have plenty of time."
        self.assertNotEqual(engine._paced_text(script, "ref", "normal", "relaxed"), script)
        self.assertEqual(engine._paced_text(script, "prompt", "normal", "relaxed"), script)
        self.assertEqual(engine._paced_text(script, "ref", "happy", "relaxed"), script)
        self.assertEqual(engine._paced_text("Hi!", "ref", "normal", "relaxed"), "Hi!")

    def test_changing_pace_reranks_cached_takes_and_rebuilds_changed_prompt(self):
        engine = caramel.CaramelEngine.__new__(caramel.CaramelEngine)
        engine._last_render = None
        voice = caramel.VOICES[0]
        engine.voices = {voice: {"vec": np.ones(64), "wpm": 150}}
        engine.vocoder = Mock()
        engine.vocoder.decode.side_effect = [np.ones(48000 * n, np.float32) * .1 for n in (3, 4, 3, 4)]
        engine._patches_batch = Mock(return_value=[(mx.ones((1, 4, 64)), True)] * 2)
        text = "one two three four five six seven eight nine ten"
        with TemporaryDirectory() as tmp, patch.object(caramel, "OUT_DIR", Path(tmp)), \
             patch.object(caramel, "_audio_quality", return_value=1.), \
             patch.object(caramel, "_master_audio", side_effect=lambda wave, rate: wave):
            for mode, seconds in [("original", 3), ("natural", 4), ("brisk", 3)]:
                self.assertEqual(engine.generate(text, best_of=2, pace=mode)[1], seconds)
            engine._patches_batch.assert_called_once()
            engine.generate(text, best_of=2, pace="relaxed")
            self.assertEqual(engine._patches_batch.call_count, 2)

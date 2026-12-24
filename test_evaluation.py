"""Evaluation tests without speech model downloads or the optional environment."""
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

import evaluation as ev
from evaluation_metrics import RATE, activity, word_errors


def recording(freq, seconds=2, sr=RATE):
    t = np.arange(int(sr * seconds)) / sr
    buf = io.BytesIO()
    sf.write(buf, 0.3 * np.sin(2 * np.pi * freq * t), sr, format="WAV")
    return base64.b64encode(buf.getvalue()).decode()


class MeasurementTests(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(word_errors("a b c", "a b c"), 0)
        self.assertEqual(word_errors("a b c", "b d"), 2)
        self.assertEqual(word_errors("a b", ""), 2)
        self.assertEqual(word_errors("hello", "hello from the other side"), 4)

    def test_pauses_are_internal_and_at_least_200ms(self):
        tone = np.ones(RATE)
        quiet = np.zeros(RATE // 5)
        samples = np.concatenate([quiet, tone, quiet, tone, quiet[:320], tone, quiet])
        start, end, count, length = activity(samples)
        self.assertEqual((start, end), (len(quiet), len(samples) - len(quiet)))
        self.assertEqual((count, length), (1, 0.2))

    def test_recording_validation(self):
        for clip in [recording(0), recording(220, .5), recording(220, 3)]:
            with self.assertRaises(ValueError):
                ev._clip(clip, 2, "Test")
        self.assertEqual(len(ev._clip(recording(440, 2, 44100), 2, "Test")), RATE * 2)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.enterContext(patch.object(ev, "RUNS", self.root))
        self.req = dict(reference=recording(440), lines=[dict(text="Hello there", audio=recording(220))])

    def test_duplicate_reference_and_invalid_counts(self):
        for changes in [dict(reference=recording(220)), dict(seeds=0), dict(seeds=True), dict(lines=[])]:
            with self.assertRaises(ValueError):
                ev._prepare(self.root, {**self.req, **changes})

    def test_nonoverlapping_seeds_and_controls_for_each_sentence(self):
        self.req["lines"].append(dict(text="What now?", audio=recording(330), style="happy"))
        rows = ev._prepare(self.root, self.req)
        for line in [1, 2]:
            items = [r for r in rows if r.get("line") == line]
            self.assertEqual([r["kind"] for r in items], ["real", "clone", "clone", *ev.VOICES])
            self.assertEqual([r["seed"] for r in items if r["kind"] == "clone"], [697, 701])

    def test_failed_generation_restores_cache_and_removes_temporary_voice(self):
        cache = object()
        engine = SimpleNamespace(voices={}, _last_render=cache, generate=Mock(side_effect=RuntimeError))
        rows = ev._prepare(self.root, self.req)
        with patch.object(ev, "build_voice"), patch.object(ev, "_validated_profile"), self.assertRaises(RuntimeError):
            ev._generate(engine, self.root, rows)
        self.assertEqual(engine.voices, {})
        self.assertIs(engine._last_render, cache)

    def test_optional_transcript_is_used_for_caramel(self):
        rows = ev._prepare(self.root, {**self.req, "transcript": "Hello there"})
        engine = SimpleNamespace(voices={}, _last_render=None, generate=Mock(side_effect=RuntimeError))
        with patch.object(ev, "build_voice") as build, patch.object(ev, "_validated_profile"):
            with self.assertRaises(RuntimeError):
                ev._generate(engine, self.root, rows, "Hello there")
        self.assertEqual(build.call_args.kwargs["transcript"], "Hello there")

    def test_transcript_reference_limits(self):
        ev._prepare(self.root, {**self.req, "transcript": " "})
        with self.assertRaises(ValueError):
            ev._prepare(self.root, {**self.req, "transcript": "a" * 601})
        with self.assertRaises(ValueError):
            ev._prepare(self.root, {**self.req, "reference": recording(440, 31), "transcript": "Hello"})

    def test_failed_run_leaves_no_recordings(self):
        with patch.object(ev, "ready", return_value=True), self.assertRaises(ValueError):
            ev.run(None, {**self.req, "reference":recording(220)})
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual(ev.progress, "")

    def test_blind_session_persistence_and_deletion(self):
        key = "a" * 32
        folder = self.root / key
        folder.mkdir()
        rows = ev._prepare(folder, self.req)
        for r in rows[1:]:
            r.update(similarity=0.45, transcript="private transcript")
        (folder / "report.json").write_text(json.dumps(dict(
            id=key, created=1, name="run", rows=rows, listeners=[])))
        trial = ev.blind(key)
        self.assertEqual(trial["reference"], rows[0]["id"])
        self.assertCountEqual([r["id"] for r in trial["clips"]], [r["id"] for r in rows[1:]])
        self.assertTrue(all(set(r) == {"id", "text"} for r in trial["clips"]))
        ratings = {r["id"]: [4, 3, 5] for r in trial["clips"]}
        for invalid in [{}, dict(ratings, extra=[1, 2, 3]), dict.fromkeys(ratings, [1, 2, 6])]:
            with self.assertRaises(ValueError):
                ev.rate(key, invalid)
        ev.rate(key, ratings)
        self.assertEqual(ev.report(key)["listeners"], [ratings])
        self.assertEqual(ev.history()["items"][0]["listeners"], 1)
        self.assertTrue(ev.audio_path(key, trial["reference"]).exists())
        for bad in ["..", "../" + key, "not-a-run"]:
            with self.assertRaises(ValueError):
                ev.delete(bad)
        ev.delete(key)
        self.assertFalse(folder.exists())


if __name__ == "__main__":
    unittest.main()

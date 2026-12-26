"""Evaluation and voice matching tests without speech model downloads or the optional environment."""
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import soundfile as sf

import caramel
import evaluation as ev
import voice_match as vm
from evaluation_models import RATE, activity, word_errors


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

    def test_invalid_requests_leave_no_recordings(self):
        cases = [
            ("duplicate audio", dict(reference=self.req["lines"][0]["audio"]), "separate recording"),
            ("zero seeds", dict(seeds=0), "seeds"),
            ("boolean seeds", dict(seeds=True), "seeds"),
            ("no sentences", dict(lines=[]), "sentences"),
            ("long transcript", dict(transcript="a" * 601), "600 characters"),
            ("long transcribed clip", dict(reference=recording(440, 31), transcript="Hello"), "30 seconds"),
        ]
        for reason, changes, message in cases:
            with self.subTest(reason=reason), patch.object(ev, "ready", return_value=True):
                with self.assertRaisesRegex(ValueError, message):
                    ev.run(None, {**self.req, **changes})
                self.assertEqual(list(self.root.iterdir()), [])
                self.assertEqual(ev.progress, "")

    def test_nonoverlapping_seeds_and_controls_for_each_sentence(self):
        self.req["transcript"] = " "  # A blank transcript is valid audio-only input.
        self.req["lines"].append(dict(text="What now?", audio=recording(330), style="happy"))
        rows = ev._prepare(self.root, self.req)
        for line in [1, 2]:
            items = [r for r in rows if r.get("line") == line]
            self.assertEqual([r["kind"] for r in items], ["real", "clone", "clone", *ev.VOICES])
            self.assertEqual([r["seed"] for r in items if r["kind"] == "clone"], [697, 701])

    def test_generation_passes_transcript_and_restores_state_on_failure(self):
        for transcript, cache in [(None, object()), ("Hello there", None)]:
            with self.subTest(transcript=transcript), patch.object(ev, "build_voice") as build, \
                 patch.object(ev, "_validated_profile"), patch.object(ev, "progress", ""):
                rows = ev._prepare(self.root, {**self.req, "transcript": transcript})
                engine = SimpleNamespace(voices={}, _last_render=cache, generate=Mock(side_effect=RuntimeError))
                with self.assertRaises(RuntimeError):
                    ev._generate(engine, self.root, rows, transcript)
                self.assertEqual(build.call_args.kwargs["transcript"], transcript)
                self.assertEqual(engine.voices, {})
                self.assertIs(engine._last_render, cache)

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

    def test_diagnostic_blind_preferences_use_playable_ids_and_keep_labels_private(self):
        key = "b" * 32
        folder = self.root / key
        folder.mkdir()
        rows = ev._prepare(folder, dict(self.req, diagnostic=True, seeds=1))
        sample = rows[-1]
        alternate = {**sample, "id": "c" * 32}
        rows.append(alternate)
        attempts = [[dict(id=sample["id"]), dict(id="d" * 32)], [dict(id=alternate["id"])]]
        groups = [dict(id=str(i), profile=f"private-{i}", line=1, seed=697,
                       attempts=a, match=None, default=a[0]["id"]) for i, a in enumerate(attempts)]
        (folder / "report.json").write_text(json.dumps(dict(
            id=key, created=1, name="run", rows=rows, version=2,
            settings={"groups": groups}, listeners=[])))
        trial = ev.blind(key)
        self.assertNotIn("private-", json.dumps(trial))
        self.assertCountEqual([take for g in trial["groups"] for take in g["takes"]],
                              [sample["id"], alternate["id"]])
        pair, = trial["pairs"]
        self.assertNotIn(pair["id"], pair["takes"])
        ratings = {r["id"]: [4, 4, 4] for r in trial["clips"]}
        with self.assertRaisesRegex(ValueError, "favorite"):
            ev.rate(key, ratings, {"0": ["d" * 32], "1": []})
        ev.rate(key, ratings, {"0": [sample["id"]], "1": []}, {pair["id"]: "tie"})
        self.assertEqual(ev.report(key)["pair_preferences"], [{pair["id"]: "tie"}])


class MatchTests(unittest.TestCase):
    def test_delivery_breaks_close_ties_without_restricting_expressive_range(self):
        ref = np.array([130, 200, 300, .1, -5, -6, -8, -10, -15])
        wide, flat, darker, pauses = (ref.copy() for _ in range(4))
        wide[2] = 450
        flat[:3] = [195, 200, 205]
        darker[-2:] -= 12
        pauses[3] = .4
        for changed in (wide, flat, darker, pauses):
            self.assertGreater(vm.delivery_cost(ref, changed, False), 0)
        for changed in (wide, pauses):
            self.assertEqual(vm.delivery_cost(ref, changed, True), 0)
        for changed in (flat, darker):
            self.assertGreater(vm.delivery_cost(ref, changed, True), 0)
        features = {"flat": flat, "wide": wide, "wrong": ref}
        with patch.object(vm, "speaker_encoder"), \
             patch.object(Path, "is_file", lambda p: p.name in ("delivery.npy", "expressive")), \
             patch.object(np, "load", return_value=ref), \
             patch.object(vm.json, "load", return_value=[("Hi", list(features), None)] * 2), \
             patch.object(vm, "speech_recognizer", return_value=(Mock(), str.lower)), \
             patch.object(vm, "read_clip", side_effect=features.get), \
             patch.object(vm, "delivery", side_effect=lambda x: x), \
             patch.object(vm, "score", side_effect=[(0,-.80), (0,-.795), (1,-.99),
                                                  (0,-.80), (0,-.72), (1,-.99)]):
            self.assertEqual(vm._worker(), ["wide", "flat"])

    def test_take_ranking_by_words_similarity_and_pace(self):
        # Each score is (word errors, negative speaker similarity).
        takes = {"fast": (0, -.8), "natural": (0, -.79), "wrong": (1, -.99), "different": (0, -.76)}
        script = "one two three four five six"
        cases = [
            ("one", {"wrong": (1, -.95), "weak": (0, -.52), "first": (0, -.8), "tie": (0, -.8)}, None, "first"),
            ("two", {"more errors": (2, -.7), "fewer errors": (1, -.5)}, 175, "fewer errors"),
            (script, takes, None, "fast"),
            (script, takes, 180, "natural"),
        ]
        groups = [(text, list(scores), target) for text, scores, target, _ in cases]
        results = [score for _, scores, _, _ in cases for score in scores.values()]
        with patch.object(vm, "speaker_encoder", return_value=Mock()), \
             patch.object(Path, "is_file", lambda p: p.name == "speaker.npy"), \
             patch.object(np, "load", return_value=np.ones(192)), \
             patch.object(vm.json, "load", return_value=groups), \
             patch.object(vm, "speech_recognizer", return_value=(Mock(), str.lower)), \
             patch.object(vm, "read_clip", side_effect=lambda n: range(vm.RATE * (1 if n == "fast" else 2))), \
             patch.object(vm, "score", side_effect=results):
            self.assertEqual(vm._worker(), [winner for _, _, _, winner in cases])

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
            self.assertTrue((tmp / "expressive").is_file())
            np.testing.assert_array_equal(np.load(tmp / "delivery.npy"), profile["delivery"])
            self.assertEqual(len(vm.read_clip(tmp / "0-1.wav")), 16000)
            return ["0-1.wav", "1-0.wav"]

        profile = {"speaker": np.ones(192, dtype=np.float32), "delivery": np.zeros(9)}
        with patch.object(vm, "_run", side_effect=check):
            groups = [("Hello", [silent, reference]), ("World", [-reference])]
            a, b = vm.select(profile, groups, 24000, expressive=True)
            self.assertIs(a, reference)
            np.testing.assert_array_equal(b, -reference)
            self.assertFalse(folder.exists())
            with self.assertRaisesRegex(ValueError, "No usable"):
                vm.select(profile, [("Hello", [silent])], 24000)

    def test_caramel_skips_unfinished_takes_and_does_not_score_pauses(self):
        engine = caramel.CaramelEngine.__new__(caramel.CaramelEngine)
        engine.voices = {"test": {"speaker": np.ones(192)}}
        engine.refresh_voices = Mock()
        engine._patches_batch = Mock(return_value=[("a",False), ("b",True)])
        engine.vocoder = Mock()

        def select(profile, groups, rate, target, *, expressive):
            self.assertFalse(expressive)
            self.assertEqual(target, 175)
            self.assertEqual(list(groups), [("Hi there", ["b"])])
            return [np.zeros(48000)]

        with patch.object(vm, "ready", return_value=True), patch.object(caramel, "_master_audio", return_value="b"), \
             patch.object(vm, "select", side_effect=select), \
             tempfile.TemporaryDirectory() as tmp, patch.object(caramel, "OUT_DIR", Path(tmp)):
            _, seconds, _ = engine.generate("Hi<p:200>there", voice="test", match=True)
            self.assertEqual(seconds, 1)
            engine.vocoder.decode.assert_called_once_with("b")
            with self.assertRaisesRegex(ValueError, "enabled"):
                engine.generate("Hi", voice="old", match=True)


if __name__ == "__main__":
    unittest.main()

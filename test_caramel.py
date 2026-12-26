"""Regression checks for inference operations. No model weights required."""

import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np
import soundfile as sf

import caramel
import speech_pace as pace
import voice_match
from caramel import (VOICES, CaramelEngine, FlowEstimator, _Render, _apply_rope, _cconv,
                     _snake, _upsample_trimmed, discover_voices)
from caramel_metal import rotate_qk, snake_conv_snake
from caramel_audiovae import AudioVAEEncoder, HOP
from voice_clone import (TranscriptMismatch, build_voice, create_voice, preview_references,
                         reference_selection, safe_name, save_voice, trim_edges)
from web import _reference_path


@unittest.skipUnless(mx.metal.is_available(), "Metal GPU required")
class MetalTests(unittest.TestCase):
    def test_rotations_match_separate_heads(self):
        rng = np.random.default_rng(18)
        x = mx.array(rng.standard_normal((8, 11, 2560), dtype=np.float32), dtype=mx.bfloat16)
        angles = rng.standard_normal((11, 64), dtype=np.float32)
        angles = np.tile(angles, (1, 2))
        cos, sin = mx.array(np.cos(angles)), mx.array(np.sin(angles))
        heads = x.reshape(8, 11, 20, 128).transpose(0, 2, 1, 3)
        expected = _apply_rope(heads[:, :16], heads[:, 16:18], cos, sin)
        for a, b in zip(rotate_qk(x, cos, sin), expected):
            self.assertTrue(mx.array_equal(a, b).item())

    def test_fused_audio_matches_reference_including_partial_blocks(self):
        rng = np.random.default_rng(97)
        x = mx.array(rng.standard_normal((1, 113, 32), dtype=np.float32))
        w = mx.array(rng.standard_normal((32, 7, 1), dtype=np.float32))
        bias = mx.array(rng.standard_normal(32, dtype=np.float32))
        a, a2 = [mx.array(rng.random((1, 1, 32), dtype=np.float32)) for _ in range(2)]
        for dilation in (1, 3, 9):
            expected = _snake(_cconv(_snake(x, a), w, bias, 6 * dilation, dilation, 32), a2)
            actual = snake_conv_snake(x, a, w, bias, dilation, a2)
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


class RenderTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_opus_loopback_matches_ogg_audio(self):
        ffmpeg = shutil.which("ffmpeg")
        noise = np.random.default_rng(8).uniform(-.25, .25, 7680 * 7).astype("<f4").tobytes()
        with patch.dict(caramel._loopback_supported, {ffmpeg: False}):
            original = caramel._opus_roundtrip(ffmpeg, 48000, noise)
        with patch.dict(caramel._loopback_supported, {ffmpeg: True}), \
             patch.object(subprocess, "check_output", wraps=subprocess.check_output) as run:
            self.assertEqual(caramel._opus_roundtrip(ffmpeg, 48000, noise), original)
            if not caramel._loopback_supported[ffmpeg]:
                self.skipTest("Installed FFmpeg lacks loopback decoding")
            self.assertEqual(run.call_count, 1)

    def test_loopback_fallback_uses_ogg_and_caches_unsupported_ffmpeg(self):
        cases = [("truncated", b"short", 1), ("unsupported", subprocess.CalledProcessError(1, "ffmpeg"), 2)]
        for reason, failure, attempts in cases:
            responses = [failure] + [b"ogg", b"complete"] * attempts
            with self.subTest(reason=reason), patch.dict(caramel._loopback_supported, clear=True), \
                 patch.object(subprocess, "check_output", side_effect=responses) as run:
                for _ in range(attempts):
                    self.assertEqual(caramel._opus_roundtrip("ffmpeg", 48000, b"original"), b"complete")
                self.assertEqual(sum("-dec" in call.args[0] for call in run.call_args_list), 1)

    def test_overlapped_scoring_preserves_selection_and_stop_penalties(self):
        rng = np.random.default_rng(84)
        ref = rng.normal(size=64).astype(np.float32)
        patches = np.tile(ref, (1, 16, 1))
        wave = np.sin(np.arange(24000, dtype=np.float32) * .02)
        takes = [(patches, wave, False), (-patches, wave, True),
                 (patches, wave, True), (patches, wave[:100], True)]
        scores = [caramel._audio_quality(w, 48000) for _, w, _ in takes]
        self.assertEqual(caramel._score_candidates(takes, ref), 2)
        self.assertEqual(caramel._score_candidates(takes, ref, scores=scores), 2)

    def test_independent_lines_finish_out_of_order(self):
        engine = CaramelEngine.__new__(CaramelEngine)
        engine._get_schedule = Mock(return_value=([0, 1], [0, 1], [0, 1], 1))
        engine._get_flow_step = Mock(return_value=lambda x, *args: x)

        def group(value, length):
            noise = mx.full((4, 1, 1), value)
            for _ in range(length):
                pred = yield noise, noise, noise, list(range(4))
                self.assertTrue(mx.array_equal(noise, pred).item())
            return value

        tasks = [group(1, 3), group(2, 1), group(3, 2)]
        self.assertEqual(engine._run_groups(tasks, 2, "flat125"), [1, 2, 3])
        self.assertEqual([call.args[0] for call in engine._get_flow_step.call_args_list], [12, 8, 4])

    def test_reuse_only_completed_overlapping_seeds(self):
        audio = np.zeros(32, dtype=np.float32)
        takes = [(np.full((1, 4, 2), i), audio, i != 2) for i in range(4)]
        render = _Render((), 697, audio, takes)
        self.assertEqual(render.overlapping_takes(698), {0: takes[1], 2: takes[3]})
        self.assertEqual(render.overlapping_takes(696), {1: takes[0], 2: takes[1]})
        self.assertEqual(render.overlapping_takes(701), {})

    def test_cached_stops_can_shorten_a_previous_take(self):
        engine = CaramelEngine.__new__(CaramelEngine)
        engine.patch_size = engine.feat_dim = 1
        hidden = mx.zeros((1, 2))
        engine._prepare_prefix = Mock(return_value=(hidden, hidden, mx.zeros((1, 1, 1)), (), 1, 24, 32))
        engine.model = Mock()
        engine.model.lm_to_dit_proj = engine.model.res_to_dit_proj = lambda x: x
        engine.model.estimator.cond_proj = lambda x: x
        engine._get_schedule = Mock(return_value=([0, 1], [0, 1], [0, 1], 1))
        engine._get_flow_step = Mock(return_value=lambda x, *args: x)
        # The one new take stops on patch 4. All later steps replay cached stops.
        state = mx.zeros((4, 2))
        advance = Mock(return_value=(mx.ones((4,), dtype=mx.int32), state, state))
        engine._get_ar_step = Mock(return_value=advance)
        reused = {k: (np.zeros((1, length, 1)), None, True)
                  for k, length in enumerate([4, 5, 18])}
        takes = engine._patches_batch("Hi", VOICES[0], 1, 2, "normal", "flat125", 4, reused)
        self.assertEqual([(p.shape[1], stopped) for p, stopped in takes],
                         [(4, True), (5, True), (9, False), (4, True)])
        self.assertEqual(advance.call_count, 3)

    def test_repeat_saves_a_new_file_and_changes_invalidate_cache(self):
        engine = CaramelEngine.__new__(CaramelEngine)
        engine._last_render = None
        engine.voices = {voice: {"vec": None} for voice in VOICES}
        engine.vocoder = Mock()
        engine.vocoder.decode.return_value = np.zeros(4800, dtype=np.float32)
        engine._patches_batch = Mock(return_value=[(mx.zeros((1, 4, 2)), True)] * 4)
        with TemporaryDirectory() as tmp, patch("caramel.OUT_DIR", Path(tmp)), \
                patch("caramel._score_candidates", return_value=0):
            first, _, _ = engine.generate("Hello")
            second, _, _ = engine.generate("Hello")
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            engine._patches_batch.assert_called_once()
            engine.generate("Hello", seed=698)
            self.assertEqual(engine.vocoder.decode.call_count, 5)
            for kwargs in (dict(style="happy"), dict(voice=VOICES[1]), dict(steps=10),
                           dict(schedule="flat125"), dict(best_of=3)):
                engine.generate("Hello", **kwargs)
                self.assertEqual(engine._patches_batch.call_args.args[-1], {})
                engine.generate("Hello")
            engine.generate("Different text")
            self.assertEqual(engine._patches_batch.call_args.args[-1], {})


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


class VoiceProfileTests(unittest.TestCase):
    def test_names_cannot_escape_the_voice_directory(self):
        self.assertEqual(safe_name(' my.voice-1 '), 'my.voice-1')
        for name in ('', '..', '../voice', 'a/b', '-voice', 'two words', 123, 'x' * 49):
            with self.subTest(name=name), self.assertRaises(ValueError):
                safe_name(name)

    @staticmethod
    def profile(name, length=4):
        raw = {f"{name}.{key}": mx.zeros((layers, 1, 2, length, 128), dtype=mx.bfloat16)
               for key, layers in (("bk", 14), ("bv", 14), ("rk", 4), ("rv", 4))}
        raw[f"{name}.vec"] = mx.ones(64)
        return raw

    def test_discovery_skips_broken_and_duplicate_profiles(self):
        with TemporaryDirectory() as tmp, patch("caramel.VOICE_DIR", Path(tmp)), patch("sys.stderr"):
            root = Path(tmp)
            mx.save_safetensors(str(root / "zed.safetensors"), self.profile("zed"))
            (root / "broken.safetensors").touch()
            (root / "caramel-2-female.safetensors").touch()
            (root / "link.safetensors").symlink_to(root / "zed.safetensors")
            for name, tensor in (("size", mx.ones(3)), ("nan", mx.full((64,), float("nan")))):
                raw = self.profile(name)
                raw[f"{name}.vec"] = tensor
                mx.save_safetensors(str(root / f"{name}.safetensors"), raw)
            self.assertEqual(discover_voices(), (*VOICES, "zed"))

    def test_profile_updates_are_visible_to_running_engine_and_invalidate_audio(self):
        engine = CaramelEngine.__new__(CaramelEngine)
        engine._profile_versions = {}
        engine.voices = dict.fromkeys(VOICES)
        engine._last_render = None
        with TemporaryDirectory() as tmp, patch("caramel.VOICE_DIR", Path(tmp)):
            data = self.profile("example")
            path = save_voice(engine, data, "example")
            self.assertIn("example", engine.voices)
            with self.assertRaises(ValueError):
                save_voice(engine, data, "example")
            with self.assertRaises(ValueError):
                save_voice(engine, data, VOICES[0])
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            engine._last_render = _Render(("text", "example"), 0, np.zeros(1), [])
            path.unlink()
            self.assertEqual(engine.refresh_voices(), VOICES)
            self.assertIsNone(engine._last_render)
            mx.save_safetensors(str(path), data)
            self.assertEqual(engine.refresh_voices(), (*VOICES, "example"))

    def test_failed_profile_load_is_retried_on_next_refresh(self):
        engine = CaramelEngine.__new__(CaramelEngine)
        engine._profile_versions = {}
        engine.voices = dict.fromkeys(VOICES)
        engine._last_render = None
        with TemporaryDirectory() as tmp, patch("caramel.VOICE_DIR", Path(tmp)):
            path = Path(tmp) / "flaky.safetensors"
            mx.save_safetensors(str(path), self.profile("flaky"))
            with patch("caramel.mx.load", side_effect=OSError("busy")):
                self.assertEqual(engine.refresh_voices(), VOICES)
            self.assertNotIn(path, engine._profile_versions)
            self.assertEqual(engine.refresh_voices(), (*VOICES, "flaky"))

    def test_concurrent_creation_cannot_overwrite_another_profile(self):
        with TemporaryDirectory() as tmp, patch("caramel.VOICE_DIR", Path(tmp)):
            path = Path(tmp) / "race.safetensors"
            original_save = mx.save_safetensors

            def concurrent_save(filename, tensors):
                original_save(filename, tensors)
                path.write_bytes(b"other writer")

            with patch("voice_clone.mx.save_safetensors", concurrent_save), self.assertRaises(ValueError):
                save_voice(Mock(), self.profile("race"), "race")
            self.assertEqual(path.read_bytes(), b"other writer")
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_reference_is_trimmed_before_resampling_and_padded_before_encoding(self):
        # Long edge silence can go, but leave a margin, short edges and internal pauses intact.
        phrase = np.r_[np.ones(8000), np.zeros(16000), np.ones(8000)]
        np.testing.assert_array_equal(trim_edges(np.pad(phrase, 16000)), np.pad(phrase, 3200))
        np.testing.assert_array_equal(trim_edges(np.pad(phrase, 4800)), np.pad(phrase, 4800))
        with self.assertRaisesRegex(ValueError, "Too little"):
            trim_edges(np.pad(np.ones(640), 16000))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.wav"
            original = np.pad(phrase.astype(np.float32) * .5, 16000)
            sf.write(path, original, 16000, subtype="FLOAT")
            with patch.object(voice_match, "ready", return_value=False):
                (preview,), (clip,) = preview_references([path], 12, None)
            np.testing.assert_array_equal(clip, original[slice(*preview["bounds"])])
            selected, bounds, _ = reference_selection(path, 12, selection=preview["bounds"])
            np.testing.assert_array_equal(selected[slice(*bounds)], clip)
            self.assertEqual(preview["pauses"], 1)
            check = dict(bounds=preview["bounds"], lost_words=True, heard="end", original_words="the end",
                         warnings=[])
            with patch.object(voice_match, "review_references", return_value=[check]):
                (restored,), (clip,) = preview_references([path], 12, "The end.")
            self.assertEqual(restored["bounds"], [0, len(original)])
            np.testing.assert_array_equal(clip, original)
            stereo = np.zeros((88200, 2), dtype=np.float32)
            stereo[:44100, 0] = np.sin(np.arange(44100) * 0.05)
            stereo[44100:] = np.nan
            sf.write(path, stereo, 44100, subtype="FLOAT")
            encoder = Mock(side_effect=lambda audio: audio)
            audio, sr = AudioVAEEncoder.encode_file(encoder, path, max_seconds=1, patch_size=4)
            self.assertEqual(sr, 44100)
            self.assertEqual(audio.shape, (1, 7 * 4 * HOP, 1))
            self.assertAlmostEqual(float(mx.max(audio)), 0.5, places=2)
            self.assertTrue(mx.all(audio[:, 16000:] == 0).item())

    def test_invalid_recordings_do_not_reach_the_encoder(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.wav"
            encoder = Mock()
            for clip in (np.zeros(0), np.ones(8000), np.zeros(16000), np.full(16000, np.nan)):
                sf.write(path, clip, 16000, subtype="FLOAT")
                with self.assertRaises(ValueError):
                    AudioVAEEncoder.encode_file(encoder, path)
            for seconds in (0, 61, float("inf"), float("nan")):
                with self.assertRaisesRegex(ValueError, "between"):
                    AudioVAEEncoder.encode_file(encoder, path, max_seconds=seconds)
            # A transcribed clip may not be truncated, even by one sample.
            sf.write(path, np.ones(16001), 16000)
            with self.assertRaisesRegex(ValueError, "complete transcribed"):
                AudioVAEEncoder.encode_reference(encoder, path, 1, 4, full_clip=True)
            encoder.assert_not_called()

    def test_web_reference_paths_stay_within_the_chosen_clip(self):
        with TemporaryDirectory() as tmp, patch('web.ROOT', Path(tmp)):
            clip = Path(tmp) / 'ref.wav'
            clip.touch()
            self.assertEqual(_reference_path('ref.wav'), clip.resolve())
            self.assertEqual(_reference_path(str(clip)), clip.resolve())
            with self.assertRaises(ValueError):
                _reference_path('missing.wav')

    def prompted_profile(self):
        return {**self.profile("v", length=9),
                "v.prompt": mx.ones((1, 7, 4, 64), dtype=mx.bfloat16),
                "v.transcript": mx.array(list(b"Morning."), dtype=mx.uint8)}

    def test_optional_profile_fields(self):
        raw = self.profile("v")
        self.assertNotIn("speaker", caramel._validated_profile(raw, "v"))
        for reason, invalid in [("zero norm", mx.zeros(192)), ("size", mx.ones(64)),
                                ("nonfinite", mx.full((192,), float("nan")))]:
            with self.subTest(speaker=reason), self.assertRaisesRegex(ValueError, "matching vector"):
                caramel._validated_profile({**raw, "v.speaker": invalid}, "v")
        raw["v.speaker"] = mx.ones(192) / np.sqrt(192).item()
        self.assertEqual(caramel._validated_profile(raw, "v")["speaker"].shape, (192,))
        delivery = [120, 200, 300, -1, -5, -7, -8, -10, -15]
        raw["v.delivery"] = mx.array(delivery)
        np.testing.assert_array_equal(caramel._validated_profile(raw, "v")["delivery"], delivery)
        for bad in (delivery[:-1], [201, *delivery[1:]], [float("nan"), *delivery[1:]]):
            with self.assertRaisesRegex(ValueError, "delivery"):
                caramel._validated_profile({**raw, "v.delivery": mx.array(bad)}, "v")

        raw = self.prompted_profile()
        self.assertEqual(caramel._validated_profile(raw, "v")["transcript"], "Morning.")
        for key in ("v.transcript", "v.prompt"):
            with self.subTest(missing=key), self.assertRaises(ValueError):
                caramel._validated_profile({k: v for k, v in raw.items() if k != key}, "v")
        for key, bad in [("v.prompt", mx.zeros((1, 6, 4, 64), dtype=mx.bfloat16)),
                         ("v.transcript", mx.array([255], dtype=mx.uint8))]:
            with self.subTest(invalid=key), self.assertRaises(ValueError):
                caramel._validated_profile({**raw, key: bad}, "v")
        raw.update(self.profile("v", length=12))
        raw["v.lengths"] = mx.array([7, 3])
        self.assertEqual(caramel._validated_profile(raw, "v")["prompt"].shape[1], 7)
        for lengths in ([7, 0, 3], [3, 7], [7, 2], [7., 3.]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                caramel._validated_profile({**raw, "v.lengths": mx.array(lengths)}, "v")

    def test_invalid_transcripts_rejected_before_encoding(self):
        for text in ("x" * 601, False):
            with self.assertRaisesRegex(ValueError, "[Tt]ranscript"):
                build_voice(None, "missing.wav", "v", transcript=text)
        with TemporaryDirectory() as tmp, patch.object(caramel, "VOICE_DIR", Path(tmp)), \
             patch.object(voice_match, "analyze_references", return_value={"suggestion": "Hello!"}), \
             patch("voice_clone._encoder") as encoder:
            path = Path(tmp) / "sample.wav"
            sf.write(path, np.sin(np.arange(16000) * .1), 16000)
            with self.assertRaisesRegex(TranscriptMismatch, "Hello!"):
                create_voice(None, path, "v", checkpoint=path, transcript="Hallo", review_transcript=True)
            self.assertFalse((Path(tmp) / "v.safetensors").exists())
            with self.assertRaisesRegex(ValueError, "three"):
                build_voice(None, path, "v", checkpoint=path, extra_references=[path] * 4)
            encoder.assert_not_called()

    def test_continuation_positions_and_tone_fallback(self):
        engine = caramel.CaramelEngine.__new__(caramel.CaramelEngine)
        engine.voices = {"v": caramel._validated_profile(self.prompted_profile(), "v")}
        engine.tokenizer = Mock()
        engine.tokenizer.encode.side_effect = lambda text: [1] + [5] * len(text.split())
        engine.max_length = 8192
        engine.patch_size, engine.feat_dim = 4, 64
        h = mx.ones((1,1,32))
        engine._prefill = Mock(return_value=(h,h,[],[]))
        _, _, cond, _, n, cap, _ = engine._prepare_prefix("Next.", "v", "normal", "flat125")
        self.assertEqual(n, 9 + 4 + 7)
        self.assertEqual(cap, 22)
        self.assertTrue(mx.all(cond == 1).item())
        engine.tokenizer.encode.assert_called_with("Morning. Next.")
        _, _, cond, _, _, _, _ = engine._prepare_prefix("Next.", "v", "happy", "flat125")
        self.assertIsNone(engine._prefill.call_args.args[-1])
        self.assertTrue(mx.all(cond == 0).item())


class FlowTests(unittest.TestCase):
    def test_compact_decoder_preserves_both_guidance_rows_for_live_takes(self):
        cfg = dict(hidden_size=64, intermediate_size=128, num_layers=1, num_heads=2, head_dim=32)
        estimator = FlowEstimator(cfg, kv_heads=1, eps=1e-5, rope=None, feat_dim=16)
        rng = np.random.default_rng(42)
        inputs = [mx.array(rng.standard_normal(shape, dtype=np.float32))
                  for shape in [(4, 4, 16), (8, 2, 64), (1, 1, 64), (8, 4, 64)]]
        expected = estimator.velocity(*inputs)
        compact = mx.compile(estimator.velocity)
        for rows in ([0, 2, 4, 6], [1, 3, 5, 7], [3, 7]):
            with self.subTest(rows=rows):
                active = mx.array(rows)
                actual = compact(*inputs, active)
                np.testing.assert_allclose(np.asarray(actual[active]), np.asarray(expected[active]), atol=1e-5)


class VocoderTests(unittest.TestCase):
    def test_upsampling_matches_trimmed_transposed_convolution(self):
        rng = np.random.default_rng(42)
        # Second layer at a patch boundary, wide/narrow projections, odd stride and short inputs.
        for channels, outputs, stride, lengths in [(1024, 512, 6, (672, 704)), (2048, 32, 8, (16,)),
                                                   (64, 32, 5, (384, 192)), (32, 32, 2, (400,))]:
            w = mx.array(rng.standard_normal((outputs, 2 * stride, channels), dtype=np.float32)) * 0.01
            for frames in lengths:
                with self.subTest(channels=channels, frames=frames, stride=stride):
                    x = mx.array(rng.standard_normal((1, frames, channels), dtype=np.float32))
                    expected = mx.conv_transpose1d(x, w, stride=stride)[:, :-stride]
                    actual = _upsample_trimmed(x, w, stride)
                    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-5)

    def test_dilated_depthwise_matches_direct_convolution(self):
        rng = np.random.default_rng(697)
        channels = 32
        weights = mx.array(rng.standard_normal((channels, 7, 1), dtype=np.float32))
        bias = mx.array(rng.standard_normal(channels, dtype=np.float32))
        for dil in (3, 9):
            history = 6 * dil
            for frames in (1, 8, 9, 32):
                # Full utterances need left padding. Streaming supplies history.
                for pad in (history, 0):
                    with self.subTest(dil=dil, frames=frames, pad=pad):
                        shape = (2, frames + history - pad, channels)
                        x = mx.array(rng.standard_normal(shape, dtype=np.float32))
                        padded = mx.pad(x, [(0, 0), (pad, 0), (0, 0)])
                        expected = mx.conv1d(padded, weights, dilation=dil, groups=channels) + bias
                        actual = _cconv(x, weights, bias, pad, dil, channels)
                        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-6)


if __name__ == "__main__":
    unittest.main()

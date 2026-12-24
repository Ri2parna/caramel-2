"""Transcribed Caramel reference and adapter regression checks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import mlx.core as mx
import numpy as np
import soundfile as sf

import caramel
from caramel_audiovae import AudioVAEEncoder
from voice_clone import build_voice


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.raw = {f"v.{k}": mx.zeros((layers, 1, 2, 9, 128), dtype=mx.bfloat16)
                    for k, layers in (("bk",14), ("bv",14), ("rk",4), ("rv",4))}
        self.raw.update({"v.vec": mx.ones(64), "v.prompt": mx.ones((1,7,4,64), dtype=mx.bfloat16),
                         "v.transcript": mx.array(list("Morning.".encode()), dtype=mx.uint8)})

    def profile(self):
        return caramel._validated_profile(self.raw, "v")

    def test_adapter_requires_valid_full_prompt(self):
        self.assertEqual(self.profile()["transcript"], "Morning.")
        for key in ("v.transcript", "v.prompt"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                caramel._validated_profile({k:v for k,v in self.raw.items() if k != key}, "v")
        for key, bad in [("v.prompt", mx.zeros((1, 6, 4, 64), dtype=mx.bfloat16)),
                         ("v.transcript", mx.array([255], dtype=mx.uint8))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                caramel._validated_profile({**self.raw, key: bad}, "v")

    def test_invalid_transcripts_rejected_before_encoding(self):
        for text in ("x" * 601, False):
            with self.assertRaisesRegex(ValueError, "[Tt]ranscript"):
                build_voice(None, "missing.wav", "v", transcript=text)

    def test_full_clip_never_silently_truncates_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.wav"
            sf.write(path, np.ones(16001), 16000)
            encoder = Mock()
            with self.assertRaisesRegex(ValueError, "complete transcribed"):
                AudioVAEEncoder.encode_reference(encoder, path, 1, 4, full_clip=True)
            encoder.assert_not_called()

    def test_continuation_positions_and_tone_fallback(self):
        engine = caramel.CaramelEngine.__new__(caramel.CaramelEngine)
        engine.voices = {"v": self.profile()}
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

"""AudioVAE V2 waveform encoder for Caramel-2 voice cloning.

Caramel-2 ships only the *decoder* half of VoxCPM2's AudioVAE (``vocoder.safetensors``).
This module supplies the missing 16 kHz waveform -> 64-d latent encoder.  The weights
come from VoxCPM2's ``audiovae.safetensors`` and are compatible with Caramel's vocoder:
its decoder weights match ``weights/vocoder.safetensors`` to float32 precision.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple

import mlx.core as mx
import numpy as np
import soundfile as sf
from scipy import signal

ENCODER_DIM = 128
LATENT_DIM = 64
RATES = [2, 5, 8, 8]
HOP = math.prod(RATES)
SAMPLE_RATE = 16000
DEFAULT_CLONE_SECONDS = 12.0
MAX_CLONE_SECONDS = 60.0
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "weights" / "audiovae.safetensors"


def _wn(v: mx.array, g: mx.array) -> mx.array:
    """Fold PyTorch weight_norm(g, v) into one MLX [out, kernel, in] weight."""
    v = np.asarray(v, dtype=np.float32)
    g = np.asarray(g, dtype=np.float32)
    norm = np.linalg.norm(v, axis=(1, 2), keepdims=True) + 1e-12
    return mx.array(np.ascontiguousarray((g * v / norm).transpose(0, 2, 1)), dtype=mx.float32)


def _snake(x: mx.array, alpha: mx.array) -> mx.array:
    s = mx.sin(alpha * x)
    return x + (1.0 / (alpha + 1e-9)) * (s * s)


def _conv(x: mx.array, w: mx.array, b: Optional[mx.array], left: int,
          stride: int = 1, dilation: int = 1, groups: int = 1) -> mx.array:
    if left:
        x = mx.pad(x, [(0, 0), (left, 0), (0, 0)])
    y = mx.conv1d(x, w, stride=stride, dilation=dilation, groups=groups)
    return y if b is None else y + b


class _ResidualUnit:
    def __init__(self, sd: dict, prefix: str, channels: int, dilation: int):
        p = f"{prefix}.block.1"
        self.w1, self.b1 = _wn(sd[f"{p}.weight_v"], sd[f"{p}.weight_g"]), sd[f"{p}.bias"].astype(mx.float32)
        self.a0 = mx.array(np.asarray(sd[f"{prefix}.block.0.alpha"]).transpose(0, 2, 1), dtype=mx.float32)
        p = f"{prefix}.block.3"
        self.w3, self.b3 = _wn(sd[f"{p}.weight_v"], sd[f"{p}.weight_g"]), sd[f"{p}.bias"].astype(mx.float32)
        self.a2 = mx.array(np.asarray(sd[f"{prefix}.block.2.alpha"]).transpose(0, 2, 1), dtype=mx.float32)
        self.dilation = dilation
        self.groups = channels

    def __call__(self, x: mx.array) -> mx.array:
        pad = 3 * self.dilation * 2
        y = _conv(_snake(x, self.a0), self.w1, self.b1, pad, dilation=self.dilation, groups=self.groups)
        # The 1x1 projection inside a residual unit is not depthwise.
        return x + _conv(_snake(y, self.a2), self.w3, self.b3, 0)


class _EncoderBlock:
    def __init__(self, sd: dict, index: int, in_ch: int, out_ch: int, stride: int):
        base = f"encoder.block.{index}"
        self.units = [_ResidualUnit(sd, f"{base}.block.{i}", in_ch, d) for i, d in enumerate((1, 3, 9))]
        self.a = mx.array(np.asarray(sd[f"{base}.block.3.alpha"]).transpose(0, 2, 1), dtype=mx.float32)
        p = f"{base}.block.4"
        self.w, self.b = _wn(sd[f"{p}.weight_v"], sd[f"{p}.weight_g"]), sd[f"{p}.bias"].astype(mx.float32)
        self.left = math.ceil(stride / 2) * 2 - (stride % 2)
        self.stride = stride

    def __call__(self, x: mx.array) -> mx.array:
        for unit in self.units:
            x = unit(x)
        # VoxCPM2's encoder applies depthwise groups only inside residual units;
        # the downsampling projection itself is a normal convolution.
        return _conv(_snake(x, self.a), self.w, self.b, self.left, stride=self.stride)


class AudioVAEEncoder:
    """VoxCPM2 AudioVAE V2 encoder, channel-last (B, T, C) throughout."""

    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT):
        sd = mx.load(str(checkpoint))
        self.first = _wn(sd["encoder.block.0.weight_v"], sd["encoder.block.0.weight_g"])
        self.first_b = sd["encoder.block.0.bias"].astype(mx.float32)
        self.first_left = 6
        in_ch = ENCODER_DIM
        self.blocks: List[_EncoderBlock] = []
        for i, stride in enumerate(RATES):
            out_ch = in_ch * 2
            self.blocks.append(_EncoderBlock(sd, i + 1, in_ch, out_ch, stride))
            in_ch = out_ch
        self.mu_w = _wn(sd["encoder.fc_mu.weight_v"], sd["encoder.fc_mu.weight_g"])
        self.mu_b = sd["encoder.fc_mu.bias"].astype(mx.float32)
        mx.eval(self.first, self.first_b, self.mu_w, self.mu_b)

    def __call__(self, audio: mx.array) -> mx.array:
        """Encode one or more 16 kHz mono waveforms shaped (B, T, 1)."""
        if audio.ndim != 3 or audio.shape[-1] != 1:
            raise ValueError("audio must have shape (batch, frames, 1)")
        x = _conv(audio.astype(mx.float32), self.first, self.first_b, self.first_left)
        for block in self.blocks:
            x = block(x)
        return _conv(x, self.mu_w, self.mu_b, 2)

    def encode_file(self, path: str | Path, max_seconds: float = DEFAULT_CLONE_SECONDS,
                    patch_size: int = 1) -> Tuple[mx.array, int]:
        """Read a bounded reference and return its latents and original sample rate."""
        latent, sr, _ = AudioVAEEncoder.encode_reference(self, path, max_seconds, patch_size)
        return latent, sr

    def encode_reference(self, path: str | Path, max_seconds: float, patch_size: int, *, full_clip=False):
        """Also return the exact unpadded 16 kHz clip for optional speaker matching."""
        audio, sr = read_reference(path, max_seconds, full_clip=full_clip)
        return encode_audio(self, audio, patch_size), sr, audio


def read_reference(path, max_seconds, *, full_clip=False):
    if not 1 <= max_seconds <= MAX_CLONE_SECONDS:
        raise ValueError("Use between 1 and 60 seconds of reference audio.")
    try:
        with sf.SoundFile(str(path)) as source:
            sr = source.samplerate
            if source.channels not in (1, 2):
                raise ValueError("Choose a mono or stereo recording.")
            if not 8000 <= sr <= 384000:
                raise ValueError("Choose a recording sampled at 8 to 384 kHz.")
            if full_clip and source.frames > int(sr * max_seconds):
                raise ValueError(f"Use a complete transcribed clip up to {max_seconds:g} seconds. "
                                 "The transcript must match the entire recording.")
            audio = source.read(frames=int(sr * max_seconds), dtype="float32", always_2d=True)
    except sf.SoundFileError as exc:
        raise ValueError("Cannot read this recording. Try a WAV or FLAC file.") from exc
    if len(audio) < sr:
        raise ValueError("Choose a recording with at least one second of speech.")
    audio = audio.mean(axis=1)
    if not np.isfinite(audio).all():
        raise ValueError("Recording contains invalid audio samples.")
    if np.ptp(audio) < 1e-4:
        raise ValueError("Recording is silent or too quiet. Choose a clearer clip.")

    if sr != SAMPLE_RATE:
        audio = signal.resample_poly(audio, SAMPLE_RATE, sr).astype(np.float32)

    return audio, sr


def encode_audio(encoder, audio, patch_size, *, continuation=False):
    # Left padding keeps continuation aligned to the final real sample.
    pad = (-len(audio)) % (HOP * patch_size)
    if pad:
        audio = np.pad(audio, (pad, 0) if continuation else (0, pad))
    latent = encoder(mx.array(audio[None, :, None]))
    mx.eval(latent)
    return latent


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Test the AudioVAE encoder")
    p.add_argument("wav")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--max-seconds", type=float, default=DEFAULT_CLONE_SECONDS)
    a = p.parse_args()
    enc = AudioVAEEncoder(a.checkpoint)
    z, sr = enc.encode_file(a.wav, max_seconds=a.max_seconds)
    print(z.shape, float(mx.max(mx.abs(z))), float(mx.mean(mx.abs(z))))

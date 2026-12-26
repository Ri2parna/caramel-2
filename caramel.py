"""Caramel-2: text to speech on Apple Silicon, with MLX."""

import argparse
import copy
import json
import math
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, lru_cache, partial
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import ndimage, signal
from tokenizers import Tokenizer

import speech_pace
import voice_match
from caramel_metal import rotate_qk, snake_conv_snake

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT if (ROOT / "model.safetensors").exists() else ROOT / "weights"
OUT_DIR = ROOT / "generations"
VOICE_DIR = ROOT / "voices"
VOICE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
VOICES = ("caramel-2-female", "caramel-2-male")
STYLES = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}
SCHEDULES = {
    "cosine125_180": ("cosine", 1.25, 1.80),
    "cosine130_185": ("cosine", 1.30, 1.85),
    "linear120_185": ("linear", 1.20, 1.85),
    "flat125": ("flat", 1.25, 1.25),
}
SAMPLE_RATE = 48000
FAST_STEPS = 7

BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")


def _voice_tensors(raw: dict, name: str) -> Dict[str, object]:
    """Extract the five conditioning tensors for one voice from a checkpoint."""
    return {
        "bk": raw[f"{name}.bk"].astype(mx.bfloat16),
        "bv": raw[f"{name}.bv"].astype(mx.bfloat16),
        "rk": raw[f"{name}.rk"].astype(mx.bfloat16),
        "rv": raw[f"{name}.rv"].astype(mx.bfloat16),
        "vec": np.array(raw[f"{name}.vec"], dtype=np.float32),
    }


def _profile_files():
    """Ignore temporary writes, directories, symlinks and built-in names."""
    for path in sorted(VOICE_DIR.glob("*.safetensors")):
        if (VOICE_NAME.fullmatch(path.stem) and path.stem not in VOICES
                and not path.is_symlink() and path.is_file()):
            yield path


def _validated_profile(raw, name):
    """Check the Caramel-2 profile format before it reaches attention or scoring."""
    if f"{name}.delta" in raw:
        raise ValueError("Fine-tuned voice profiles are no longer supported.")
    tensors = _voice_tensors(raw, name)
    shape = tensors["bk"].shape
    # Two reference markers surround at least one audio patch. Reserve
    # space in the 8192-position context for BOS, text, audio start and generation.
    if len(shape) != 5 or not 3 <= shape[3] <= 8192 - 5:
        raise ValueError("Invalid voice context length.")
    for key, layers in (("bk", 14), ("bv", 14), ("rk", 4), ("rv", 4)):
        if tensors[key].shape != (layers, 1, 2, shape[3], 128):
            raise ValueError(f"Invalid {key} dimensions.")
    vec = tensors["vec"]
    if vec.shape != (64,) or not np.isfinite(vec).all() or not np.linalg.norm(vec):
        raise ValueError("Invalid speaker vector.")
    finite = [mx.all(mx.isfinite(tensors[k])) for k in ("bk", "bv", "rk", "rv")]
    if not mx.all(mx.stack(finite)).item():
        raise ValueError("Invalid samples in voice context.")
    if f"{name}.wpm" in raw:
        wpm = raw[f"{name}.wpm"]
        if wpm.shape != (1,) or wpm.dtype != mx.int32 or not 80 <= wpm.item() <= 300:
            raise ValueError("Invalid reference pace.")
        tensors["wpm"] = wpm.item()
    if f"{name}.speaker" in raw:
        speaker = np.asarray(raw[f"{name}.speaker"], dtype=np.float32)
        if speaker.shape != (192,) or not np.isclose(np.linalg.norm(speaker), 1, atol=1e-4):
            raise ValueError("Invalid voice matching vector.")
        tensors["speaker"] = speaker
    if f"{name}.delivery" in raw:
        features = np.asarray(raw[f"{name}.delivery"], dtype=np.float32)
        if ("speaker" not in tensors or features.shape != (9,) or not np.isfinite(features).all()
                or not (np.all(features[:3] == 0) or 65 <= features[0] <= features[1] <= features[2] <= 500)
                or not (features[3] == -1 or 0 <= features[3] <= 1)
                or np.any(features[4:] < -60) or np.any(features[4:] > 0)):
            raise ValueError("Invalid voice delivery features.")
        tensors["delivery"] = features
    primary = shape[3] - 2
    if f"{name}.lengths" in raw:
        lengths = raw[f"{name}.lengths"]
        if (lengths.ndim != 1 or lengths.dtype != mx.int32 or not 2 <= lengths.size <= 4
                or min(lengths.tolist()) < 1 or sum(lengths.tolist()) != primary):
            raise ValueError("Invalid reference lengths.")
        primary = lengths[0].item()
    if any(f"{name}.{key}" in raw for key in ("prompt", "transcript")):
        prompt = raw.get(f"{name}.prompt")
        words = raw.get(f"{name}.transcript")
        if (prompt is None or prompt.shape != (1, primary, 4, 64)
                or prompt.shape[1] > 188 or prompt.dtype != mx.bfloat16
                or not mx.all(mx.isfinite(prompt)).item()):
            raise ValueError("Invalid continuation audio.")
        if words is None or words.ndim != 1 or words.dtype != mx.uint8 or not 1 <= words.size <= 2400:
            raise ValueError("Invalid continuation transcript.")
        text = bytes(words.tolist()).decode("utf-8")
        if not 1 <= len(text.strip()) <= 600:
            raise ValueError("Invalid continuation transcript.")
        tensors.update(prompt=prompt, transcript=text)
    return tensors


def _load_profiles(paths):
    for path in paths:
        try:
            profile = _validated_profile(mx.load(str(path)), path.stem)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            print(f"Skipping invalid voice profile {path}: {exc}", file=sys.stderr)
            continue
        yield path.stem, profile


def discover_voices() -> Tuple[str, ...]:
    """List usable profiles without loading the speech model."""
    return (*VOICES, *(name for name, _ in _load_profiles(_profile_files())))


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class CaramelTokenizer:
    def __init__(self, path: Path):
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


# ---------------------------------------------------------------------------
# Caramel-2 Transformer Backbone
# ---------------------------------------------------------------------------

def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rope(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array) -> Tuple[mx.array, mx.array]:
    dtype = q.dtype
    qf, kf = q.astype(mx.float32), k.astype(mx.float32)
    return ((qf * cos) + (_rotate_half(qf) * sin)).astype(dtype), ((kf * cos) + (_rotate_half(kf) * sin)).astype(dtype)


class RotaryTable:
    def __init__(self, head_dim: int, theta: float, max_pos: int, orig_max_pos: int,
                 short_factor: List[float], long_factor: List[float], cache_len: int):
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        ext = np.array(long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32)
        freqs = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        self.cos = mx.array(np.cos(angles) * factor, dtype=mx.float32)
        self.sin = mx.array(np.sin(angles) * factor, dtype=mx.float32)

    def slice(self, length: int, offset: int = 0) -> Tuple[mx.array, mx.array]:
        return self.cos[offset:offset + length], self.sin[offset:offset + length]

    def at(self, pos: mx.array) -> Tuple[mx.array, mx.array]:
        return self.cos[pos][None, None, None, :], self.sin[pos][None, None, None, :]


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.scale = head_dim ** -0.5
        self.qkv_proj = nn.Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    def __call__(self, x: mx.array, rope: Optional[Tuple[mx.array, mx.array]], causal: bool,
                 past_kv: Optional[Tuple[mx.array, mx.array]] = None):
        B, L, _ = x.shape
        qkv = self.qkv_proj(x)
        if (not causal and rope is not None and L == 11 and qkv.dtype == mx.bfloat16
                and (self.heads, self.kv_heads, self.head_dim) == (16, 2, 128)
                and mx.metal.is_available() and mx.default_device() == mx.gpu):
            q, k = rotate_qk(qkv, *rope)
            v = qkv[:, :, self.q_dim + self.kv_dim:]
        else:
            q, k, v = mx.split(qkv, [self.q_dim, self.q_dim + self.kv_dim], axis=-1)
            q = q.reshape(B, L, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(B, L, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if rope is not None:
                q, k = _apply_rope(q, k, *rope)
        v = v.reshape(B, L, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if past_kv is not None:
            k = mx.concatenate([past_kv[0], k], axis=2)
            v = mx.concatenate([past_kv[1], v], axis=2)
        mask = "causal" if (causal and (L > 1 or past_kv is not None)) else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, self.q_dim)), (k, v)

    def step(self, x: mx.array, rope: Optional[Tuple[mx.array, mx.array]],
             kc: mx.array, vc: mx.array, pos: mx.array, mask: mx.array):
        B = x.shape[0]
        q, k, v = mx.split(self.qkv_proj(x), [self.q_dim, self.q_dim + self.kv_dim], axis=-1)
        q = q.reshape(B, 1, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, 1, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, 1, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        start = pos.reshape(1)
        kc = mx.slice_update(kc, k, start, axes=(2,))
        vc = mx.slice_update(vc, v, start, axes=(2,))
        out = mx.fast.scaled_dot_product_attention(q, kc, vc, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, 1, self.q_dim)), kc, vc


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.intermediate = intermediate
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        g, u = mx.split(self.gate_up_proj(x), [self.intermediate], axis=-1)
        return self.down_proj(nn.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int, heads: int, kv_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=eps)

    def __call__(self, x: mx.array, rope, causal: bool, past_kv: Optional[Tuple[mx.array, mx.array]] = None):
        h, kv = self.self_attn(self.input_layernorm(x), rope, causal, past_kv)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kv

    def step(self, x: mx.array, rope, kc: mx.array, vc: mx.array, pos: mx.array, mask: mx.array):
        h, kc, vc = self.self_attn.step(self.input_layernorm(x), rope, kc, vc, pos, mask)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kc, vc


class TransformerStack(nn.Module):
    def __init__(self, hidden: int, intermediate: int, layers: int, heads: int, kv_heads: int,
                 head_dim: int, eps: float, vocab_size: int = 0, rope: Optional[RotaryTable] = None):
        super().__init__()
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = [TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps) for _ in range(layers)]
        self.norm = nn.RMSNorm(hidden, eps=eps)
        self._rope = rope

    def __call__(self, x: mx.array, causal: bool = True,
                 past_kvs: Optional[Tuple[mx.array, mx.array]] = None, pos_offset: int = 0):
        rope = self._rope.slice(x.shape[1], pos_offset) if self._rope is not None else None
        kvs = []
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            x, kv = layer(x, rope, causal, past)
            kvs.append(kv)
        return self.norm(x), kvs

    def step(self, x: mx.array, kcs: List[mx.array], vcs: List[mx.array], pos: mx.array, mask: mx.array):
        rope = self._rope.at(pos) if self._rope is not None else None
        nks, nvs = [], []
        for i, layer in enumerate(self.layers):
            x, kc, vc = layer.step(x, rope, kcs[i], vcs[i], pos, mask)
            nks.append(kc)
            nvs.append(vc)
        return self.norm(x), nks, nvs


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim: int, latent_dim: int, scale: int):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        h = mx.tanh(self.in_proj(x))
        return self.out_proj(mx.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.special_token = mx.zeros((1, 1, 1, h), dtype=mx.bfloat16)
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, P, _ = x.shape
        h = self.in_proj(x)
        cls = mx.broadcast_to(self.special_token.astype(h.dtype), (B, T, 1, h.shape[-1]))
        out, _ = self.encoder(mx.concatenate([cls, h], axis=2).reshape(B * T, P + 1, h.shape[-1]), causal=False)
        return out[:, 0, :].reshape(B, T, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_2(nn.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.hidden = h
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.cond_proj = nn.Linear(feat_dim, h, bias=True)
        self.out_proj = nn.Linear(h, feat_dim, bias=True)
        self.time_mlp = TimeMLP(h)
        self.delta_time_mlp = TimeMLP(h)
        self.decoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def _sin_emb(self, val: float) -> mx.array:
        half = self.hidden // 2
        freq = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1)))
        ang = 1000.0 * float(val) * freq
        return mx.array(np.concatenate([np.sin(ang), np.cos(ang)])[None, :], dtype=mx.bfloat16)

    def time_table(self, t_span: np.ndarray) -> mx.array:
        dt0 = self.delta_time_mlp(self._sin_emb(0.0))
        table = mx.stack([self.time_mlp(self._sin_emb(float(t))) + dt0 for t in t_span[:-1]], axis=0)[:, :, None, :]
        mx.eval(table)
        return table

    def velocity(self, x: mx.array, both_mu: mx.array, t_emb: mx.array, both_cond: mx.array,
                 active: Optional[mx.array] = None) -> mx.array:
        xp = self.in_proj(x)
        seq = mx.concatenate([both_mu, mx.broadcast_to(t_emb, (both_mu.shape[0], 1, self.hidden)), both_cond,
                              mx.concatenate([xp, xp], axis=0)], axis=1)
        # Keep both projections at the original batch size for consistent rounding.
        # Only the independent decoder sequences can be compacted here.
        hidden, _ = self.decoder(seq if active is None else seq[active], causal=False)
        hidden = hidden[:, -x.shape[1]:, :]
        if active is not None:
            full = mx.zeros((seq.shape[0], x.shape[1], self.hidden), dtype=hidden.dtype)
            full[active] = hidden
            hidden = full
        return self.out_proj(hidden)


class CaramelAcousticModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        b = cfg["backbone"]
        lm_rope = RotaryTable(b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                              b["rope_short_factor"], b["rope_long_factor"], cfg["max_length"])
        local_rope = RotaryTable(cfg["flow"]["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                                 b["rope_short_factor"], b["rope_long_factor"], 64)
        self.base_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["num_layers"],
                                        b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                        vocab_size=b["vocab_size"], rope=lm_rope)
        self.residual_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["residual_layers"],
                                            b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                            rope=None if b["residual_no_rope"] else lm_rope)
        self.feat_encoder = PatchEncoder(cfg["encoder"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.estimator = FlowEstimator(cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.fsq_layer = BottleneckQuantizer(b["hidden_size"], cfg["fsq_dim"], cfg["fsq_scale"])
        self.enc_to_lm_proj = nn.Linear(cfg["encoder"]["hidden_size"], b["hidden_size"], bias=True)
        self.lm_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.res_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.fusion_concat_proj = nn.Linear(b["hidden_size"] * 2, b["hidden_size"], bias=True)
        self.stop_proj = nn.Linear(b["hidden_size"], b["hidden_size"], bias=True)
        self.stop_head = nn.Linear(b["hidden_size"], 2, bias=False)

    def load_checkpoint(self, path: Path) -> None:
        raw = mx.load(str(path))
        renamed = {(k[len("feat_decoder."):] if k.startswith("feat_decoder.estimator.") else k): v.astype(mx.bfloat16)
                   for k, v in raw.items()}
        # Fuse projection weights for Apple Silicon inference
        fused = {}
        consumed = set()
        for k in list(renamed.keys()):
            if k in consumed:
                continue
            if k.endswith(".self_attn.q_proj.weight"):
                pre = k[:-len("q_proj.weight")]
                qk, kk, vk = pre + "q_proj.weight", pre + "k_proj.weight", pre + "v_proj.weight"
                fused[pre + "qkv_proj.weight"] = mx.concatenate([renamed[qk], renamed[kk], renamed[vk]], axis=0)
                consumed.update((qk, kk, vk))
            elif k.endswith(".mlp.gate_proj.weight"):
                pre = k[:-len("gate_proj.weight")]
                gk, uk = pre + "gate_proj.weight", pre + "up_proj.weight"
                fused[pre + "gate_up_proj.weight"] = mx.concatenate([renamed[gk], renamed[uk]], axis=0)
                consumed.update((gk, uk))
            elif not k.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".mlp.up_proj.weight")):
                fused[k] = renamed[k]
        self.load_weights(list(fused.items()), strict=True)
        mx.eval(self.parameters())


# ---------------------------------------------------------------------------
# Caramel-2 Audio Vocoder
# ---------------------------------------------------------------------------

@partial(mx.compile, shapeless=True)
def _snake(x: mx.array, a: mx.array) -> mx.array:
    s = mx.sin(a * x)
    return x + (1.0 / (a + 1e-9)) * (s * s)


def _cconv(x: mx.array, w: mx.array, b: mx.array, pad: int, dil: int = 1, groups: int = 1) -> mx.array:
    if dil > 1 and groups == x.shape[-1] == w.shape[0]:
        # Each residue class modulo dil is an independent depthwise convolution.
        # Fold adjacent frames into channels to use MLX's faster unit-dilation path.
        batch, frames, channels = x.shape
        length = frames + pad - (w.shape[1] - 1) * dil
        right = -(frames + pad) % dil
        if pad or right:
            x = mx.pad(x, [(0, 0), (pad, right), (0, 0)])
        x = x.reshape(batch, -1, channels * dil)
        y = mx.conv1d(x, mx.tile(w, (dil, 1, 1)), groups=channels * dil)
        return y.reshape(batch, -1, channels)[:, :length, :] + b
    if pad > 0:
        x = mx.pad(x, [(0, 0), (pad, 0), (0, 0)])
    return mx.conv1d(x, w, stride=1, padding=0, dilation=dil, groups=groups) + b


def _upsample_trimmed(x: mx.array, w: mx.array, stride: int) -> mx.array:
    """Upsample a complete utterance, omitting the final overlap."""
    batch, frames, channels = x.shape
    outputs, kernel, _ = w.shape
    # With a kernel twice the stride, each frame contributes to two output blocks.
    # These shape ranges matched MLX 0.32.5's accumulation order on M5. Other
    # sizes can change rounding, so use MLX there. For the second layer the
    # transition falls between 21 and 22 patches (32 frames per patch).
    second = channels == 1024 and outputs == 512 and stride == 6
    separate = (channels == 2048 and frames <= 1024) or (second and frames <= 672)
    paired = (channels <= 512 and frames >= 384) or (second and frames >= 704)
    if kernel == 2 * stride and separate:
        # Project each frame before adding the overlap.
        parts = (x @ w.reshape(-1, channels).T).reshape(batch, frames, outputs, 2, stride)
        parts = parts.transpose(0, 1, 3, 4, 2)
        tail = mx.pad(parts[:, :-1, 1], [(0, 0), (1, 0), (0, 0), (0, 0)])
        return (parts[:, :, 0] + tail).reshape(batch, frames * stride, outputs)
    if kernel == 2 * stride and paired:
        # The narrower layers sum both contributions in one dot product.
        prev = mx.pad(x[:, :-1], [(0, 0), (1, 0), (0, 0)])
        pairs = mx.concatenate([x, prev], axis=-1)
        weights = w.reshape(outputs, 2, stride, channels).transpose(2, 0, 1, 3)
        y = pairs @ weights.reshape(stride * outputs, 2 * channels).T
        return y.reshape(batch, frames * stride, outputs)
    return mx.conv_transpose1d(x, w, stride=stride)[:, :-stride, :]


class CaramelVocoder:
    def __init__(self, path: Path, rates: List[int]):
        sd = {k: v.astype(mx.float32) for k, v in mx.load(str(path)).items()}
        self.rates = rates
        self.in0_w, self.in0_b, self.in0_g = sd["in0.w"], sd["in0.b"], int(sd["in0.w"].shape[0])
        self.in1_w, self.in1_b = sd["in1.w"], sd["in1.b"]
        self.blocks = []
        for bi, stride in enumerate(rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            rus = []
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                rus.append((sd[f"{rp}.a0"], sd[f"{rp}.w1"], sd[f"{rp}.b1"], int(sd[f"{rp}.w1"].shape[0]),
                            dil, 6 * dil, sd[f"{rp}.a2"], sd[f"{rp}.w3"], sd[f"{rp}.b3"]))
            self.blocks.append((sd[f"{bp}.sr_scale"], sd[f"{bp}.sr_bias"], sd[f"{bp}.up_a"],
                                sd[f"{bp}.up_w"], sd[f"{bp}.up_b"], stride, pad * 2 - (stride % 2), rus))
        self.out_a, self.out_w, self.out_b = sd["out.a"], sd["out.w"], sd["out.b"]
        mx.eval(*sd.values())

    def decode(self, latents: mx.array, state: Optional[dict] = None) -> np.ndarray:
        """Decode a full utterance or carry convolution history between live chunks."""
        def causal(key, x, w, b, pad, groups=1, dil=1):
            if state is not None:
                # The next chunk needs exactly the inputs covered by left padding.
                if key in state:
                    x = mx.concatenate([state[key], x], axis=1)
                else:
                    x = mx.pad(x, [(0, 0), (pad, 0), (0, 0)])
                state[key] = x[:, -pad:, :]
                pad = 0
            return _cconv(x, w, b, pad=pad, dil=dil, groups=groups)

        fused = (state is None and latents.shape[0] == 1 and mx.metal.is_available()
                 and mx.default_device() == mx.gpu)
        x = causal("in", latents.astype(mx.float32), self.in0_w, self.in0_b, 6, self.in0_g)
        x = _cconv(x, self.in1_w, self.in1_b, pad=0)
        for i, (sr_s, sr_b, up_a, up_w, up_b, stride, trim, rus) in enumerate(self.blocks):
            x = _snake(x * sr_s + sr_b, up_a)
            if state is None:
                x = _upsample_trimmed(x, up_w, stride)
            else:
                # A transposed convolution overlaps the next block by one stride.
                # Accumulate that tail before bias or the nonlinear residual layers.
                x = mx.conv_transpose1d(x, up_w, stride=stride)
                tail = x[:, -trim:, :]
                x = x[:, :-trim, :]
                if i in state:
                    x = mx.concatenate([x[:, :trim, :] + state[i], x[:, trim:, :]], axis=1)
                state[i] = tail
            x = x + up_b
            for j, (a0, w1, b1, g1, dil, pad, a2, w3, b3) in enumerate(rus):
                if fused and w1.shape == (x.shape[2], 7, 1):
                    y = snake_conv_snake(x, a0, w1, b1, dil, a2)
                else:
                    y = causal((i, j), _snake(x, a0), w1, b1, pad, g1, dil)
                    y = _snake(y, a2)
                x = x + _cconv(y, w3, b3, pad=0)
            if state is None:
                mx.async_eval(x)
        x = mx.tanh(causal("out", _snake(x, self.out_a), self.out_w, self.out_b, 6))
        mx.eval(x, state or {})
        return np.array(x[0, :, 0], dtype=np.float32)


# ---------------------------------------------------------------------------
# Output Voice Conditioning & Loudness Mastering
# ---------------------------------------------------------------------------

_loopback_supported = {}


def _opus_roundtrip(ffmpeg, rate, samples):
    """Use FFmpeg's loopback decoder when available, keeping libopus in both directions."""
    fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
    ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
    encoder = ff + fmt + ["-i", "-", "-c:a", "libopus", "-application", "voip", "-b:a", "48k",
                          "-frame_duration", "20", "-vbr", "on"]
    if _loopback_supported.get(ffmpeg, True):
        try:
            decoded = subprocess.check_output(
                encoder + ["-f", "null", "-", "-c:a", "libopus", "-dec", "0:0",
                           "-filter_complex", "[dec:0]anull[out]", "-map", "[out]"] + fmt + ["-"],
                input=samples, stderr=subprocess.PIPE)
            if len(decoded) == len(samples):
                return decoded
        except subprocess.CalledProcessError:
            # Older builds lack loopback decoding. Keep the original Ogg path.
            _loopback_supported[ffmpeg] = False
    enc = subprocess.check_output(encoder + ["-f", "ogg", "-"], input=samples)
    return subprocess.check_output(ff + ["-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-"], input=enc)


def _master_audio(audio: np.ndarray, rate: int = SAMPLE_RATE, target_lufs: float = -16.0) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if np.max(np.abs(x)) < 0.001:
        return x.astype(np.float32)

    # Clean voice high-pass at 72 Hz + subtle +1 dB presence at 2.7 kHz (Q = 0.8)
    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, x)
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    y = signal.lfilter([1.0 + alpha * a, mid, 1.0 - alpha * a],
                       [1.0 + alpha / a, mid, 1.0 - alpha / a], y)

    # Output voice conditioning
    ffmpeg = shutil.which("ffmpeg") or ("/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else None)
    if ffmpeg:
        scale = min(1.0, 0.80 / max(float(np.max(np.abs(y))), 1e-9))
        dec = _opus_roundtrip(ffmpeg, rate, (y * scale).astype("<f4").tobytes())
        y = np.frombuffer(dec, "<f4").astype(np.float64)[:len(y)] / scale

    # Single-gain -16 LUFS normalization with smooth transient true-peak limiter (preserves natural dynamics)
    padded = np.pad(y, (0, max(0, round(rate * 0.4) - len(y))))
    with np.errstate(divide="ignore", invalid="ignore"):
        before = float(pyln.Meter(rate).integrated_loudness(padded))
    gain = min(24.0, target_lufs - before) if (np.isfinite(before) and before > -55.0) else 0.0
    size = rate // 1000
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
    ceiling = 10.0 ** (-1.35 / 20.0)
    for _ in range(3):
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(0.0, 20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9)))
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
            env = np.interp(np.arange(len(y)) / size, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((gain + env) / 20.0))
        else:
            out = y * factor
        out_pad = np.pad(out, (0, max(0, round(rate * 0.4) - len(out))))
        with np.errstate(divide="ignore", invalid="ignore"):
            after = float(pyln.Meter(rate).integrated_loudness(out_pad))
        if not np.isfinite(after) or not np.isfinite(before) or before <= -55.0 or gain >= 24.0 or (target_lufs - after) < 0.06:
            break
        gain = min(24.0, gain + target_lufs - after)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = out * (ceiling / peak)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# High-Level Caramel-2 Engine
# ---------------------------------------------------------------------------

def _guidance_schedule(n_steps: int, name: str = "cosine125_180") -> Tuple[np.ndarray, np.ndarray, int]:
    kind, lo, hi = SCHEDULES[name]
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    w = [0.0] * zero
    for i in range(n_steps - zero):
        u = i / max(1, n_steps - zero - 1)
        if kind == "cosine":
            u = (1.0 - math.cos(math.pi * u)) / 2.0
        elif kind == "flat":
            u = 0.0
        w.append(lo + (hi - lo) * u)
    return t, np.array(w, dtype=np.float32), zero


@lru_cache(maxsize=4)
def _scoring_filters(sr):
    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    return sos_voice, sos_mid


def _audio_quality(wav, sr):
    """Measure a take independently while the GPU decodes the next one."""
    sos_voice, sos_mid = _scoring_filters(sr)
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)

    if len(wav) < win * 4:
        return None

    # 1. Single-voice harmonic clarity (HNR) & creaky vocal fry penalty
    band = signal.sosfilt(sos_voice, wav).astype(np.float32)
    n_f = (len(band) - win) // hop + 1
    strides = (band.strides[0] * hop, band.strides[0])
    frames = np.lib.stride_tricks.as_strided(band, shape=(n_f, win), strides=strides)
    frms = np.sqrt(np.mean(frames * frames, axis=1))
    p90 = float(np.percentile(frms, 90)) + 1e-8
    voiced = frames[frms > max(0.012, 0.25 * p90)]
    if len(voiced) >= 4:
        v = voiced - voiced.mean(axis=1, keepdims=True)
        spec = np.fft.rfft(v, n=nfft, axis=1)
        ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)
        e0 = ac[:, 0:1] + 1e-8
        r_win = ac[:, lag_lo:lag_hi] / e0
        peaks = r_win.max(axis=1)
        peak_lags = r_win.argmax(axis=1) + lag_lo
        hnr = float(np.median(peaks))
        fry_frac = float(np.mean(peak_lags > fry_lag))
    else:
        hnr, fry_frac = 0.0, 1.0

    # 2. Pause-gap crosstalk / background murmur penalty
    mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
    m_frames = np.lib.stride_tricks.as_strided(mid, shape=(n_f, win), strides=(mid.strides[0] * hop, mid.strides[0]))
    mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
    inner = mrms[15:-15] if len(mrms) > 40 else mrms
    mp90 = float(np.percentile(inner, 90)) + 1e-8
    quiet = inner[inner <= np.percentile(inner, 35)]
    bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
    bleed_pen = max(0.0, bleed - 0.03)

    return 2.6 * hnr - 2.2 * fry_frac - 3.5 * bleed_pen


def _score_candidates(candidates: list, ref_feat: np.ndarray, sr: int = SAMPLE_RATE, scores=None,
                      words=0, target=None, *, diagnostics=None) -> int:
    """Rank batched candidates by single-voice clarity, clean pauses, speaker match, and pace consensus."""
    if len(candidates) == 1:
        return 0

    if ref_feat.ndim == 1:
        ref_vec = ref_feat.astype(np.float32)
    else:
        ref_flat = ref_feat.reshape(-1, ref_feat.shape[-1]).astype(np.float32)
        ref_norms = np.linalg.norm(ref_flat, axis=1)
        ref_vec = ref_flat[ref_norms >= np.percentile(ref_norms, 25)].mean(axis=0)
    ref_vec = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)

    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))

    ranked = {}
    for idx, (patches_np, wav, stopped) in enumerate(candidates):
        dur = len(wav) / sr
        quality = scores[idx] if scores is not None else _audio_quality(wav, sr)
        if quality is None:
            continue

        # 3. Speaker timbre fidelity in latent patch space
        flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
        cand_vec = active.mean(axis=0)
        sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))

        # 4. Batch duration consensus & clean stop
        dur_dev = abs(dur - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5

        score = quality + 1.6 * sim - 2.2 * dur_dev - stop_pen
        ranked[idx] = score, quality, sim

    if diagnostics is not None:
        diagnostics.update({i: dict(score=score, clarity=quality, latent_similarity=sim)
                            for i, (score, quality, sim) in ranked.items()})
    if not ranked:
        return 0
    best = max(ranked, key=lambda i: ranked[i][0])
    if target is None or words < speech_pace.MIN_WORDS or not candidates[best][2]:
        return best

    # Keep the existing winner as the quality baseline. A long gap or a
    # truncated take must not win simply by hitting a duration target.
    _, clarity, speaker = ranked[best]
    eligible = {}
    for i, (score, quality, sim) in ranked.items():
        _, wave, stopped = candidates[i]
        wpm = speech_pace.estimate(words, wave, sr)
        if stopped and wpm and quality >= clarity - 0.20 and sim >= speaker - 0.06:
            eligible[i] = score - 2.5 * speech_pace.distance(wpm, target)
    if diagnostics is not None:
        for i, row in diagnostics.items():
            row["pace_score"] = eligible.get(i) if best in eligible else None
    return max(eligible, key=eligible.get) if best in eligible else best


class _Render(NamedTuple):
    key: tuple
    seed: int
    audio: np.ndarray
    takes: List[Tuple[np.ndarray, np.ndarray, bool]]
    target: Optional[int] = None

    def overlapping_takes(self, seed: int) -> dict:
        # Truncated takes may need more patches with a different set of peers.
        start = self.seed - seed
        return {start + k: take for k, take in enumerate(self.takes)
                if take[2] and 0 <= start + k < len(self.takes)}


class CaramelEngine:
    def __init__(self, weights_dir: Path = WEIGHTS):
        # Keep macOS responsive on unified-memory Macs
        mx.set_memory_limit(6 * 1024**3)
        mx.set_cache_limit(256 * 1024**2)

        self.cfg = json.loads((weights_dir / "config.json").read_text())
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])

        self.tokenizer = CaramelTokenizer(weights_dir / "tokenizer.json")
        raw_voices = mx.load(str(weights_dir / "voices.safetensors"))
        self.voices: Dict[str, Dict[str, object]] = {
            v: _voice_tensors(raw_voices, v)
            for v in VOICES
            if f"{v}.bk" in raw_voices
        }
        self._last_render: Optional[_Render] = None
        self._profile_versions = {}
        self.refresh_voices()
        self.model = CaramelAcousticModel(self.cfg)
        self.model.load_checkpoint(weights_dir / "model.safetensors")
        self.vocoder = CaramelVocoder(weights_dir / "vocoder.safetensors", self.cfg["vocoder_rates"])

        self._flow_steps: Dict[int, object] = {}
        self._ar_steps: Dict[Tuple[int, int], object] = {}
        self._sched_cache: Dict[Tuple[int, str], Tuple[mx.array, mx.array, mx.array, int]] = {}

    def _get_schedule(self, n_steps: int, schedule: str = "cosine125_180"):
        key = (n_steps, schedule)
        if key not in self._sched_cache:
            t_span, w_np, zero = _guidance_schedule(n_steps, schedule)
            dts = mx.array(t_span[:-1] - t_span[1:], dtype=mx.float32)
            ws = mx.array(w_np, dtype=mx.float32)
            t_embs = self.model.estimator.time_table(t_span)
            mx.eval(dts, ws, t_embs)
            self._sched_cache[key] = (dts, ws, t_embs, zero)
        return self._sched_cache[key]

    @cached_property
    def _batch_estimator(self):
        # Store the right-hand matrices in multiplication order for larger batches.
        # Keep the original layout for smaller batches and streaming.
        est = copy.deepcopy(self.model.estimator)
        est.decoder.apply(lambda w: mx.contiguous(w.T).T if w.ndim == 2 else w)
        mx.eval(est.parameters())
        return est

    def _get_flow_step(self, batch_size: int = 1):
        if batch_size not in self._flow_steps:
            est = self._batch_estimator if batch_size >= 3 else self.model.estimator
            b = int(batch_size)

            def step(x, both_mu, t_emb, both_cond, w_s, dt_s, active=None):
                vel = est.velocity(x, both_mu, t_emb, both_cond, active)
                pos_v, neg_v = vel[:b], vel[b:]
                pf, nf = pos_v.astype(mx.float32).reshape(b, -1), neg_v.astype(mx.float32).reshape(b, -1)
                st = (mx.sum(pf * nf, axis=1, keepdims=True) / (mx.sum(nf * nf, axis=1, keepdims=True) + 1e-8))
                base = neg_v * st.reshape(b, 1, 1).astype(pos_v.dtype)
                guided = base + (w_s * (pos_v - base).astype(mx.float32)).astype(pos_v.dtype)
                return x - dt_s.astype(x.dtype) * guided

            self._flow_steps[batch_size] = mx.compile(step)
        return self._flow_steps[batch_size]

    def _get_ar_step(self, cache_len: int, batch_size: int = 1):
        key = (cache_len, batch_size)
        if key not in self._ar_steps:
            m = self.model
            nb, nr = len(m.base_lm.layers), len(m.residual_lm.layers)

            def step(pred_feat, pos, *caches):
                bk, bv = list(caches[:nb]), list(caches[nb:2 * nb])
                rk, rv = list(caches[2 * nb:2 * nb + nr]), list(caches[2 * nb + nr:])
                emb = m.enc_to_lm_proj(m.feat_encoder(pred_feat[:, None, :, :]))
                idx = mx.arange(cache_len, dtype=mx.int32)
                mask = mx.where(idx <= pos, mx.array(0.0, dtype=mx.bfloat16),
                                mx.array(-1e9, dtype=mx.bfloat16))[None, None, None, :]
                nlm, nbk, nbv = m.base_lm.step(emb, bk, bv, pos, mask)
                nlm_q = m.fsq_layer(nlm)
                rin = m.fusion_concat_proj(mx.concatenate([nlm_q, emb], axis=-1))
                nres, nrk, nrv = m.residual_lm.step(rin, rk, rv, pos, mask)
                nlm_q = nlm_q[:, 0, :]
                # Predict the stop for the next patch here so its final state update can be skipped.
                stop = mx.argmax(m.stop_head(nn.silu(m.stop_proj(nlm_q))), axis=-1)
                return (stop, nlm_q, nres[:, 0, :], *nbk, *nbv, *nrk, *nrv)

            self._ar_steps[key] = mx.compile(step)
        return self._ar_steps[key]

    def refresh_voices(self) -> Tuple[str, ...]:
        """Run on the model thread so CLI and Studio can share the same profiles."""
        versions = {}
        for path in _profile_files():
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            versions[path] = (info.st_ino, info.st_mtime_ns, info.st_size)
        if versions != self._profile_versions:
            changed = [p for p, version in versions.items() if self._profile_versions.get(p) != version]
            removed = self._profile_versions.keys() - versions.keys()
            for path in removed | set(changed):
                self.voices.pop(path.stem, None)
                if self._last_render and self._last_render.key[1] == path.stem:
                    self._last_render = None
            loaded = dict(_load_profiles(changed))
            self.voices.update(loaded)
            # Only record versions for profiles that loaded cleanly so transient errors are retried.
            next_versions = {p: v for p, v in self._profile_versions.items() if p not in removed and p not in changed}
            next_versions.update({p: versions[p] for p in changed if p.stem in loaded})
            self._profile_versions = next_versions
        builtins = tuple(name for name in VOICES if name in self.voices)
        return (*builtins, *sorted(self.voices.keys() - set(VOICES)))

    def voice_catalog(self):
        names = self.refresh_voices()
        return {"voices": names, "prompted": [v for v in names if "prompt" in self.voices[v]],
                "reference_wpm": {v: self.voices[v]["wpm"] for v in names if "wpm" in self.voices[v]},
                "match_ready": voice_match.ready(), "reference_preview": True,
                "delivery_voices": [v for v in names if "delivery" in self.voices[v]],
                "match_voices": [v for v in names if "speaker" in self.voices[v]]}

    def _paced_text(self, text, voice, style, pace):
        # Preserve expressive directions and verbatim transcribed continuations.
        # Only the model sees this instruction. Scorers use the original words.
        if (pace == "relaxed" and style == "normal" and "prompt" not in self.voices.get(voice, {})
                and speech_pace.word_count(text) >= speech_pace.MIN_WORDS):
            return "(speaking slowly and clearly, with a relaxed rhythm and natural pauses)" + text
        return text

    def _matched_outputs(self, texts, voice, seed, steps, style, schedule, start, pace, target, output=None):
        profile = self.voices.get(voice, {})
        if "speaker" not in profile:
            raise ValueError("Add a Caramel voice with voice matching enabled first.")
        voice_match.require_ready()

        def generate_groups():
            with ThreadPoolExecutor(max_workers=1) as cpu:
                for text in texts:
                    script = self._paced_text(text, voice, style, pace)
                    takes = self._patches_batch(script, voice, seed, steps, style, schedule, voice_match.TAKES)
                    # Decode on the MLX thread and master the preceding take on the CPU.
                    pending = [cpu.submit(_master_audio, self.vocoder.decode(patches), SAMPLE_RATE)
                               for patches, stopped in takes if stopped]
                    mx.clear_cache()
                    if not pending:
                        raise ValueError("No take finished. Shorten the line or change the seed.")
                    yield PAUSE_RE.sub(" ", text), [job.result() for job in pending]

        winners = voice_match.select(profile, generate_groups(), SAMPLE_RATE, target, expressive=style != "normal")
        return [self._save(wave, voice, output, start) for wave in winners]

    def _prefill(self, v, text_ids, prompt):
        """Condition both transformers on text and, optionally, a spoken continuation."""
        ref_prefix_len = int(v["bk"].shape[3])
        m = self.model
        tok_mx = mx.array(np.array(text_ids, dtype=np.int32)[None, :], dtype=mx.int32)
        text_emb = m.base_lm.embed_tokens(tok_mx)
        if prompt is not None:
            acoustic = m.enc_to_lm_proj(m.feat_encoder(prompt))
            text_emb = mx.concatenate([text_emb, acoustic], axis=1)
        enc_out, base_kvs = m.base_lm(text_emb, causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=ref_prefix_len)
        cond = mx.zeros_like(enc_out)
        if prompt is not None:
            n = len(text_ids)
            enc_out = mx.concatenate([enc_out[:, :n], m.fsq_layer(enc_out[:, n:])], axis=1)
            cond = mx.concatenate([cond[:, :n], acoustic], axis=1)

        res_in = m.fusion_concat_proj(mx.concatenate([enc_out, cond], axis=-1))
        res_out, res_kvs = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_prefix_len)
        return enc_out, res_out, base_kvs, res_kvs

    def _prepare_prefix(self, text: str, voice: str, style: str, schedule: str):
        if voice not in self.voices:
            raise ValueError(f"Unknown voice {voice!r}. Choose from: {', '.join(self.voices)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}. Choose from: {', '.join(SCHEDULES)}")

        prompt_text = f"({STYLES[style]}){text}" if STYLES[style] else text
        v = self.voices[voice]
        prompt = v.get("prompt") if style == "normal" else None
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
        cap = min(4096, 6 * (len(text_ids) - 1) + 10)
        if prompt is not None:
            text_ids = self.tokenizer.encode(v["transcript"] + " " + prompt_text) + [AUDIO_START_ID]
        ref_prefix_len = int(v["bk"].shape[3])

        prefix_len = ref_prefix_len + len(text_ids) + (prompt.shape[1] if prompt is not None else 0)
        if prefix_len + 2 > self.max_length:
            raise ValueError("This text is too long for the selected voice. Split it into shorter lines.")
        cache_len = 512
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)
        cap = min(cap, max(1, cache_len - prefix_len - 1))

        enc_out, res_out, base_kvs, res_kvs = self._prefill(v, text_ids, prompt)
        lm_h, res_h = enc_out[:, -1, :], res_out[:, -1, :]
        pad = cache_len - prefix_len
        caches = (
            *[mx.pad(kv[0], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in base_kvs],
            *[mx.pad(kv[1], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in base_kvs],
            *[mx.pad(kv[0], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in res_kvs],
            *[mx.pad(kv[1], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in res_kvs],
        )
        prefix_cond = mx.zeros((1, self.patch_size, self.feat_dim), dtype=mx.bfloat16)
        if prompt is not None:
            prefix_cond = prompt[:, -1]
        return lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len

    def _patches(self, text: str, voice: str, seed: int, steps: int, style: str,
                 schedule: str) -> Iterator[mx.array]:
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(
            text, voice, style, schedule
        )
        m = self.model
        mx.random.seed(int(seed))
        dts, ws, t_embs, zero = self._get_schedule(steps, schedule)
        flow_step = self._get_flow_step(1)
        ar_step = self._get_ar_step(cache_len, 1)
        noise = mx.random.normal((cap, 1, self.patch_size, self.feat_dim), dtype=mx.bfloat16)
        mx.eval(lm_h, res_h, prefix_cond, noise, *caches)

        stop = None
        for i in range(cap):
            mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(1, 2, -1)
            both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
            cp = m.estimator.cond_proj(prefix_cond)
            both_cond = mx.concatenate([cp, cp], axis=0)

            x = noise[i]
            for j in range(zero, steps):
                x = flow_step(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
            pred = x

            if i + 1 == cap or (i > 2 and int(stop[0].item()) == 1):
                mx.eval(pred)
                yield pred
                break
            out = ar_step(pred, mx.array(prefix_len + i, dtype=mx.int32), *caches)
            stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
            prefix_cond = pred
            mx.eval(stop, pred, lm_h, res_h, *caches)
            yield pred

    def _patches_batch(self, text: str, voice: str, seed: int, steps: int, style: str,
                       schedule: str, batch_size: int, reused=None) -> list:
        """Generate `batch_size` seeds in parallel using one shared prefix prefill."""
        b = max(1, min(4, int(batch_size)))
        if b == 1:
            seq = list(self._patches(text, voice, seed, steps, style, schedule))
            return [(mx.concatenate(seq, axis=1), True)]

        task = self._take_group(text, voice, seed, style, schedule, b, reused)
        return self._run_groups([task], steps, schedule)[0]

    def _run_groups(self, groups, steps, schedule):
        """Share the flow decoder across lines, keeping independent language-model states."""
        results = [None] * len(groups)
        pending = {k: next(group) for k, group in enumerate(groups)}
        dts, ws, t_embs, zero = self._get_schedule(steps, schedule)
        while pending:
            indices, inputs = zip(*pending.items())
            width = inputs[0][0].shape[0]
            b = len(inputs) * width
            if len(inputs) == 1:
                pred, mu, cp, live = inputs[0]
            else:
                noise, means, conditions, slots = zip(*inputs)
                pred, mu, cp = (mx.concatenate(xs, axis=0) for xs in (noise, means, conditions))
                live = [i * width + slot for i, rows in enumerate(slots) for slot in rows]
            both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
            both_cond = mx.concatenate([cp, cp], axis=0)
            # Preserve both guidance rows per take. Small batches require
            # their original shape to keep matrix multiplication rounding stable.
            active = None
            if b >= 3 and len(live) < b:
                active = mx.array(live + [k + b for k in live], dtype=mx.int32)
            flow_step = self._get_flow_step(b)
            for j in range(zero, steps):
                pred = flow_step(pred, both_mu, t_embs[j], both_cond, ws[j], dts[j], active)
            for i, k in enumerate(indices):
                try:
                    pending[k] = groups[k].send(pred[i * width:(i + 1) * width])
                except StopIteration as finished:
                    results[k] = finished.value
                    del pending[k]
        return results

    def _take_group(self, text, voice, seed, style, schedule, b, reused=None):
        """Yield each patch's inputs and receive predictions for this line's takes."""
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(
            text, voice, style, schedule
        )
        m = self.model
        lm_h = mx.repeat(lm_h, b, axis=0)
        res_h = mx.repeat(res_h, b, axis=0)
        prefix_cond = mx.repeat(prefix_cond, b, axis=0)
        caches = tuple(mx.repeat(c, b, axis=0) for c in caches)

        noises = []
        for k in range(b):
            mx.random.seed(int(seed) + k)
            noises.append(mx.random.normal((cap, 1, self.patch_size, self.feat_dim), dtype=mx.bfloat16))
        noise = mx.concatenate(noises, axis=1)

        ar_step = self._get_ar_step(cache_len, b)
        mx.eval(lm_h, res_h, prefix_cond, noise, *caches)

        seqs = [[] for _ in range(b)]
        done = [False] * b
        finish_lens = []
        runaway_cap = cap
        # A previous seed window may contain completed takes in different slots.
        # Replay their stop times so the duration cutoff still sees all candidates.
        reused = reused or {}
        lengths = {k: take[0].shape[1] // self.patch_size for k, take in reused.items()}
        live = [k for k in range(b) if k not in reused]
        stop = None
        for i in range(cap):
            if live:
                mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(b, 2, -1)
                cp = m.estimator.cond_proj(prefix_cond)
                pred = yield noise[i], mu, cp, live
                for k in live:
                    seqs[k].append(pred[k:k + 1])

            stops = stop.tolist() if live and i > 2 else [0] * b
            for k, length in lengths.items():
                stops[k] = length == i + 1
            for k in range(b):
                if not done[k] and stops[k]:
                    done[k] = True
                    finish_lens.append(i + 1)
            if all(done):
                break
            if len(finish_lens) >= (b + 1) // 2:
                runaway_cap = min(cap, int(np.median(finish_lens) * 1.35) + 4)
            if i + 1 >= runaway_cap:
                break

            live = [k for k in live if not done[k]]
            if live:
                out = ar_step(pred, mx.array(prefix_len + i, dtype=mx.int32), *caches)
                stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
                prefix_cond = pred
                mx.eval(stop, pred, lm_h, res_h, *caches)

        result = []
        for k in range(b):
            if k in reused:
                # A different set of peers can truncate an otherwise clean take.
                patches = mx.array(reused[k][0][:, :(i + 1) * self.patch_size], dtype=mx.bfloat16)
            else:
                patches = mx.concatenate(seqs[k], axis=1)
            result.append((patches, done[k]))
        return result

    def stream(self, text: str, voice: str = VOICES[0]) -> Iterator[np.ndarray]:
        """Yield contiguous mono samples as the model speaks, without writing a file."""
        if voice not in VOICES:
            self.refresh_voices()
        state = {}
        pending = []
        for patch in self._patches(text, voice, 697, FAST_STEPS, "normal", "cosine125_180"):
            pending.append(patch)
            if len(pending) == 2:  # 320 ms of audio
                yield self.vocoder.decode(mx.concatenate(pending, axis=1), state)
                pending.clear()
        if pending:
            yield self.vocoder.decode(pending[0], state)

    def generate(self, text: str, voice: str = "caramel-2-female", seed: int = 697,
                 steps: int = 16, style: str = "normal", schedule: str = "cosine125_180",
                 output: Optional[Path] = None, best_of: int = 4, match: bool = False,
                 pace: str = "natural") -> Tuple[Path, float, float]:
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        t0 = time.perf_counter()
        if voice not in VOICES:
            self.refresh_voices()
        target = speech_pace.target_wpm(pace, self.voices.get(voice, {}))
        if match:
            return self._matched_outputs([text], voice, seed, steps, style, schedule, t0, pace, target, output)[0]
        b = max(1, min(4, int(best_of)))
        script = self._paced_text(text, voice, style, pace) if b > 1 else text
        key = (text, voice, style, schedule, steps, b, script)
        previous = self._last_render
        if previous is not None and previous.key != key:
            previous = None
        if previous is not None and previous.seed == seed:
            wav = previous.audio
            if previous.target != target and b > 1:
                wav = self._select_audio(previous.takes, voice, text, target)
                self._last_render = previous._replace(audio=wav, target=target)
        else:
            reused = previous.overlapping_takes(seed) if previous and b >= 3 else {}
            raw_cands = self._patches_batch(script, voice, seed, steps, style, schedule, b, reused)
            decoded = []
            scores = None
            if len(raw_cands) > 1:
                with ThreadPoolExecutor(max_workers=1) as cpu:
                    pending = []
                    for take in self._iter_takes(raw_cands, reused):
                        decoded.append(take)
                        pending.append(cpu.submit(_audio_quality, take[1], SAMPLE_RATE))
                    scores = [job.result() for job in pending]
            else:
                decoded = list(self._iter_takes(raw_cands, reused))
            wav = self._select_audio(decoded, voice, text, target, scores)
            mx.clear_cache()
            # Keep only the last render, in CPU memory. Never read user-edited files.
            size = wav.nbytes + sum(p.nbytes + a.nbytes for p, a, _ in decoded)
            self._last_render = _Render(key, seed, wav, decoded, target) if size <= 16 * 1024**2 else None

        return self._save(wav, voice, output, t0)

    def _iter_takes(self, candidates, reused):
        for k, (patches, stopped) in enumerate(candidates):
            if k in reused and stopped:
                yield reused[k]
            else:
                audio = self.vocoder.decode(patches)
                yield np.array(patches.astype(mx.float32)), audio, stopped

    def _select_audio(self, decoded, voice, text, target, scores=None):
        best = _score_candidates(decoded, self.voices[voice]["vec"], SAMPLE_RATE, scores,
                                 speech_pace.word_count(text), target)
        return _master_audio(decoded[best][1], SAMPLE_RATE)

    def compare_takes(self, text, voice, seed, style, *, steps=16,
                      schedule="cosine125_180", pace="natural"):
        """Decode one batch for both selectors without touching the render cache."""
        start = time.perf_counter()
        profile = self.voices[voice]
        target = speech_pace.target_wpm(pace, profile)
        script = self._paced_text(text, voice, style, pace)
        raw = self._patches_batch(script, voice, seed, steps, style, schedule, 4)
        scores = {}
        try:
            decoded = list(self._iter_takes(raw, {}))
            default = _score_candidates(decoded, profile["vec"], SAMPLE_RATE,
                                        words=speech_pace.word_count(text), target=target,
                                        diagnostics=scores)
            waves = [_master_audio(wave, SAMPLE_RATE) for _, wave, _ in decoded]
        finally:
            mx.clear_cache()
        rendered = time.perf_counter() - start
        stopped = [stop for _, _, stop in decoded]
        match, match_scores = None, {}
        if "speaker" in profile:
            indices = [i for i, stop in enumerate(stopped) if stop]
            if indices:
                match, match_scores = voice_match.inspect_takes(
                    profile, PAUSE_RE.sub(" ", text), waves, indices, SAMPLE_RATE, target,
                    expressive=style != "normal")
        return dict(waves=waves, stopped=stopped, default=default, match=match,
                    default_scores=scores, match_scores=match_scores, render_seconds=rendered,
                    seconds=time.perf_counter() - start)

    def generate_many(self, texts: List[str], voice: str = VOICES[0], seed: int = 697,
                      steps: int = 16, style: str = "normal", schedule: str = "cosine125_180",
                      best_of: int = 4, match: bool = False, pace: str = "natural") -> List[Tuple[Path, float, float]]:
        """Save independent lines in input order. Each elapsed time is from the start of the job."""
        if isinstance(texts, str) or any(not text.strip() for text in texts):
            raise ValueError("Provide a list of nonempty lines.")
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        start = time.perf_counter()
        results = []
        if voice not in VOICES:
            self.refresh_voices()
        target = speech_pace.target_wpm(pace, self.voices.get(voice, {}))
        if match:
            return self._matched_outputs(texts, voice, seed, steps, style, schedule, start, pace, target) if texts else []
        # Only four-take groups retain the same projection rounding when combined.
        if best_of != 4:
            for text in texts:
                path, seconds, _ = self.generate(text, voice, seed, steps, style, schedule, best_of=best_of, pace=pace)
                results.append((path, seconds, time.perf_counter() - start))
            return results

        def finish(decoded, text):
            return self._save(self._select_audio(decoded, voice, text, target), voice, None, start)

        # Keep MLX on the calling thread. Score, master and write the preceding
        # line on the CPU while the GPU decodes the next one.
        with ThreadPoolExecutor(max_workers=1) as cpu:
            pending = None
            for i in range(0, len(texts), 4):
                groups = [self._take_group(self._paced_text(text, voice, style, pace), voice, seed, style, schedule, 4)
                          for text in texts[i:i + 4]]
                for j, candidates in enumerate(self._run_groups(groups, steps, schedule)):
                    decoded = list(self._iter_takes(candidates, {}))
                    if pending is not None:
                        results.append(pending.result())
                    pending = cpu.submit(finish, decoded, texts[i + j])
                mx.clear_cache()
            if pending is not None:
                results.append(pending.result())
        return results

    @staticmethod
    def _save(wav, voice, output, t0, sample_rate=SAMPLE_RATE):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if output is None:
            name = f"{voice}_{time.strftime('%Y%m%d_%H%M%S')}"
            out_path, take = OUT_DIR / f"{name}.wav", 2
            while out_path.exists():
                out_path, take = OUT_DIR / f"{name}_{take}.wav", take + 1
        else:
            if output.suffix.lower() != ".wav":
                output = output.with_name(output.name + ".wav")
            out_path = output if output.is_absolute() else OUT_DIR / output.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav, sample_rate, subtype="PCM_24")

        elapsed = time.perf_counter() - t0
        duration = len(wav) / sample_rate
        return out_path, duration, elapsed


def main():
    parser = argparse.ArgumentParser(description="Caramel-2 speech synthesis on Apple Silicon (MLX).")
    parser.add_argument("text", help="Text to speak (supports natural punctuation, um/uh, and <p:200>/<p:500>/<p:900>).")
    parser.add_argument("-v", "--voice", choices=discover_voices(), default="caramel-2-female",
                        help="Voice (default: caramel-2-female). Cloned voices live in voices/.")
    parser.add_argument("--tone", choices=tuple(STYLES), default="normal", help="Delivery tone (default: normal).")
    parser.add_argument("--pace", choices=speech_pace.PACES, default="natural",
                        help="Prefer a speaking pace among similar takes (default: natural).")
    parser.add_argument("--schedule", choices=tuple(SCHEDULES), default="cosine125_180", help="Guidance schedule.")
    parser.add_argument("-o", "--output", type=Path, help="Output file name, saved inside generations/ (or a full path).")
    parser.add_argument("--seed", type=int, default=697, help="Random seed (default: 697).")
    parser.add_argument("--match", action="store_true", help="Choose among four takes by words and voice similarity.")
    parser.add_argument("--fast", action="store_true",
                        help=f"Draft with one take and {FAST_STEPS} steps. Explicit --steps and --best-of take precedence.")
    parser.add_argument("--steps", type=int, help="Flow steps (default: 16; 10 is faster).")
    parser.add_argument("--best-of", type=int, choices=(1, 2, 3, 4),
                        help="Parallel candidates to generate and auto-select from (default: 4).")
    args = parser.parse_args()
    if args.match and (args.fast or args.best_of not in (None, 4)):
        parser.error("--match requires four takes and cannot be combined with --fast.")
    if args.steps is None:
        args.steps = FAST_STEPS if args.fast else 16
    if args.best_of is None:
        args.best_of = 1 if args.fast else 4

    if not args.text.strip():
        parser.error("there is no text to speak")
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    if not (WEIGHTS / "model.safetensors").exists():
        parser.error(f"the model isn't in {WEIGHTS}. README.md has the download command.")

    engine = CaramelEngine()
    try:
        path, duration, elapsed = engine.generate(args.text, voice=args.voice, seed=args.seed, steps=args.steps,
                                                  style=args.tone, schedule=args.schedule, output=args.output,
                                                  best_of=args.best_of, match=args.match, pace=args.pace)
    except ValueError as exc:
        parser.error(str(exc))
    wpm = speech_pace.file_wpm(args.text, path)
    pace_info = f", about {wpm} WPM" if wpm else ""
    print(f"Saved {path} ({duration:.2f}s audio in {elapsed:.2f}s{pace_info})")


if __name__ == "__main__":
    main()

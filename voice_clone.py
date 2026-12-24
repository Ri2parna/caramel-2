"""Create a Caramel-2 voice profile from a reference recording.

Caramel-2 normally ships two voices.  This script uses VoxCPM2's AudioVAE encoder
(the waveform -> 64-d latent front end that Caramel's own files omit) and Caramel's
loaded model to turn a short recording into the same five tensors the engine expects.

    # one-time: fetch the encoder weights (about 360 MB)
    .venv/bin/python -m huggingface_hub.cli.hf download hahihula/VoxCPM2-audiovae-safetensors audiovae.safetensors --local-dir weights

    .venv/bin/python voice_clone.py my-recording.wav --name my-voice
    .venv/bin/python caramel.py --voice my-voice "Hello there."

Only clone voices you have the right to use.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict

import mlx.core as mx
import numpy as np

import caramel
import speech_pace
import voice_match
from caramel import VOICES, VOICE_NAME, CaramelEngine, _validated_profile, discover_voices
from caramel_audiovae import DEFAULT_CHECKPOINT, DEFAULT_CLONE_SECONDS, MAX_CLONE_SECONDS, HOP, SAMPLE_RATE, AudioVAEEncoder

REF_START_ID = 103
REF_END_ID = 104


@lru_cache(maxsize=1)
def _encoder(checkpoint: Path) -> AudioVAEEncoder:
    return AudioVAEEncoder(Path(checkpoint))


def safe_name(name: object) -> str:
    """Validate a voice name, including names coming from the web form."""
    text = name.strip() if isinstance(name, str) else ""
    if len(text) > 48 or not VOICE_NAME.fullmatch(text):
        raise ValueError("Use 1–48 letters, digits, dots, dashes or underscores. Start with a letter or digit.")
    return text


def build_voice(engine: CaramelEngine, reference: str | Path, name: str,
                checkpoint: Path = DEFAULT_CHECKPOINT, max_seconds: float = DEFAULT_CLONE_SECONDS,
                enable_match: bool = False, *, transcript=None) -> Dict[str, object]:
    """Build a voice with optional continuation, reference pace and speaker matching."""
    name = safe_name(name)
    if transcript is not None and not isinstance(transcript, str):
        raise ValueError("Transcript must be text.")
    transcript = (transcript.strip() or None) if transcript is not None else None
    if transcript is not None:
        if not isinstance(transcript, str) or not 1 <= len(transcript.strip()) <= 600:
            raise ValueError("Enter the exact reference transcript (1–600 characters).")
        max_seconds = 30
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"the AudioVAE checkpoint isn't at {checkpoint}. See the README download command."
        )
    patch = engine.patch_size
    encoder = _encoder(checkpoint)
    latent, _, audio = encoder.encode_reference(reference, max_seconds, patch, full_clip=transcript is not None)
    patches = latent.reshape(1, -1, patch, engine.feat_dim)
    ref_len = patches.shape[1]

    m = engine.model
    dtype = m.base_lm.embed_tokens.weight.dtype
    zero = mx.zeros((1, 1, patch, engine.feat_dim), dtype=dtype)
    feats = mx.concatenate([zero, patches.astype(dtype), zero], axis=1)
    tokens = mx.array([[REF_START_ID] + [0] * ref_len + [REF_END_ID]], dtype=mx.int32)
    text_mask = mx.array([[[1.0]] + [[0.0]] * ref_len + [[1.0]]], dtype=dtype)
    audio_mask = mx.array([[[0.0]] + [[1.0]] * ref_len + [[0.0]]], dtype=dtype)

    feat_embed = m.enc_to_lm_proj(m.feat_encoder(feats))
    text_embed = m.base_lm.embed_tokens(tokens)
    combined = text_mask * text_embed + audio_mask * feat_embed
    enc_out, base_kvs = m.base_lm(combined, causal=True)
    enc_out = m.fsq_layer(enc_out) * audio_mask + enc_out * text_mask
    residual_in = m.fusion_concat_proj(mx.concatenate([enc_out, audio_mask * feat_embed], axis=-1))
    _, residual_kvs = m.residual_lm(residual_in, causal=True)

    tensors = {
        f"{name}.bk": mx.stack([kv[0] for kv in base_kvs]).astype(mx.bfloat16),
        f"{name}.bv": mx.stack([kv[1] for kv in base_kvs]).astype(mx.bfloat16),
        f"{name}.rk": mx.stack([kv[0] for kv in residual_kvs]).astype(mx.bfloat16),
        f"{name}.rv": mx.stack([kv[1] for kv in residual_kvs]).astype(mx.bfloat16),
        f"{name}.vec": _speaker_vector(patches),
    }
    mx.eval(*tensors.values())
    if transcript is not None:
        # Continuation must end on the final real sample. The isolated reference
        # above uses right padding instead, so encode again if alignment differs.
        pad = (-len(audio)) % (patch * HOP)
        prompt = encoder(mx.array(np.pad(audio, (pad, 0))[None, :, None])) if pad else latent
        prompt = prompt.reshape(patches.shape)
        tensors[f"{name}.prompt"] = prompt.astype(mx.bfloat16)
        tensors[f"{name}.transcript"] = mx.array(list(transcript.strip().encode()), dtype=mx.uint8)
        wpm = speech_pace.reference_wpm(transcript, audio, SAMPLE_RATE)
    else:
        wpm = voice_match.estimate_reference_pace(audio)
    if wpm is not None:
        tensors[f"{name}.wpm"] = mx.array([wpm], dtype=mx.int32)
    if enable_match:
        tensors[f"{name}.speaker"] = mx.array(voice_match.enrollment(audio))
    return tensors


def _speaker_vector(patches: mx.array) -> mx.array:
    """64-d timbre centroid, normalized the same way _score_candidates expects."""
    flat = np.array(patches, dtype=np.float32).reshape(-1, patches.shape[-1])
    norms = np.linalg.norm(flat, axis=1)
    active = flat[norms >= np.percentile(norms, 25)]
    vec = active.mean(axis=0)
    return mx.array(vec / (np.linalg.norm(vec) + 1e-8), dtype=mx.float32)


def _new_profile_path(name: str) -> Path:
    name = safe_name(name)
    path = caramel.VOICE_DIR / f"{name}.safetensors"
    if name in VOICES or path.exists() or path.is_symlink():
        raise ValueError(f"Voice {name!r} already exists. Choose another name.")
    return path


def save_voice(engine: CaramelEngine, tensors: Dict[str, object], name: str) -> Path:
    path = _new_profile_path(name)
    _validated_profile(tensors, path.stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete file. A concurrent writer cannot replace a voice,
    # even on case-insensitive volumes. The private temporary file is unlisted.
    with NamedTemporaryFile(dir=path.parent, prefix=".", suffix=".safetensors") as tmp:
        mx.save_safetensors(tmp.name, dict(tensors))
        try:
            path.hardlink_to(tmp.name)
        except FileExistsError as exc:
            raise ValueError(f"Voice {path.stem!r} already exists. Choose another name.") from exc
    engine.refresh_voices()
    return path


def delete_voice(engine: CaramelEngine, name: str) -> None:
    """Remove a saved custom profile and refresh the model's voice cache."""
    name = safe_name(name)
    if name.casefold() in {voice.casefold() for voice in VOICES}:
        raise ValueError("Built-in voices cannot be deleted.")
    path = caramel.VOICE_DIR / f"{name}.safetensors"
    if path.is_symlink() or not path.is_file():
        raise ValueError("Voice not found.")
    path.unlink()
    engine.refresh_voices()


def create_voice(engine: CaramelEngine, reference: str | Path, name: str,
                 checkpoint: Path = DEFAULT_CHECKPOINT, max_seconds: float = DEFAULT_CLONE_SECONDS,
                 enable_match: bool = False, *, transcript=None) -> Path:
    """Build and save a voice in one call, for the web server's model thread."""
    _new_profile_path(name)
    tensors = build_voice(engine, reference, name, checkpoint, max_seconds, enable_match,
                          transcript=transcript)
    return save_voice(engine, tensors, name)


def main() -> None:
    p = argparse.ArgumentParser(description="Turn a reference recording into a Caramel-2 voice.")
    p.add_argument("reference", nargs="?", help="Clean mono/stereo recording of the speaker (8–384 kHz).")
    p.add_argument("--transcript", help="Exact words spoken in the complete reference recording.")
    p.add_argument("--name", help="Name for the new voice.")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                   help="VoxCPM2 audiovae.safetensors (default: weights/audiovae.safetensors).")
    p.add_argument("--max-seconds", type=float, default=DEFAULT_CLONE_SECONDS,
                   help="Reference length from 1 to 60 seconds (default 12).")
    p.add_argument("--dry-run", action="store_true", help="Build the profile without saving it.")
    p.add_argument("--enable-match", action="store_true", help="Save a speaker vector for Caramel voice matching.")
    p.add_argument("--list", action="store_true", help="List available voices and exit.")
    args = p.parse_args()
    if args.list:
        print("\n".join(discover_voices()))
        return
    if not args.reference or not args.name:
        p.error("provide a reference recording and --name (or --list)")
    if not args.checkpoint.exists():
        p.error(f"the AudioVAE checkpoint isn't at {args.checkpoint}. See the README download command.")
    if not 1 <= args.max_seconds <= MAX_CLONE_SECONDS:
        p.error("--max-seconds must be between 1 and 60")
    try:
        name = _new_profile_path(args.name).stem
        engine = CaramelEngine()
        tensors = build_voice(engine, args.reference, name, args.checkpoint, args.max_seconds, args.enable_match,
                              transcript=args.transcript)
        if args.dry_run:
            _validated_profile(tensors, name)
            print({k: tuple(v.shape) for k, v in tensors.items()})
            return
        path = save_voice(engine, tensors, name)
    except (ValueError, OSError, RuntimeError) as exc:
        p.error(str(exc))
    print(f"Saved voice {name!r} to {path}")
    print(f"Try: .venv/bin/python caramel.py --voice {name} \"Hello there.\"")


if __name__ == "__main__":
    main()

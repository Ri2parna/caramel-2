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
import json
import warnings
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
from caramel_audiovae import (DEFAULT_CHECKPOINT, DEFAULT_CLONE_SECONDS, MAX_CLONE_SECONDS,
                              HOP, SAMPLE_RATE, AudioVAEEncoder, encode_audio, read_reference)
from evaluation_models import activity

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


class TranscriptMismatch(ValueError):
    """Studio can ask the user to review a possible transcription error."""


def edge_bounds(audio):
    """Remove long quiet edges in 100 ms increments, preserving breaths and internal pauses."""
    start, end, _, _ = activity(audio)
    margin, step = int(.16 * SAMPLE_RATE), SAMPLE_RATE // 10
    def trim(samples):
        return ((samples - margin) // step) * step if samples >= 4 * step else 0

    left, right = trim(start), trim(len(audio) - end)
    if end - start < SAMPLE_RATE // 4:
        raise ValueError("Too little audible speech. Choose a longer reference.")
    return left, len(audio) - right


def trim_edges(audio):
    start, end = edge_bounds(audio)
    return audio[start:end]


def reference_selection(path, limit, *, transcribed=False, selection=None):
    """Return the measured excerpt, exact encoder interval and offset in the source."""
    if selection is None:
        audio, _ = read_reference(path, limit, full_clip=transcribed)
        return audio, edge_bounds(audio), 0
    if (not isinstance(selection, list) or len(selection) != 2
            or any(type(n) is not int for n in selection)):
        raise ValueError("Invalid reference boundaries.")
    start, end = selection
    audio, _ = read_reference(path, MAX_CLONE_SECONDS)
    if not 0 <= start < end <= len(audio) or end - start > round(limit * SAMPLE_RATE):
        raise ValueError("Select a reference excerpt within the allowed duration.")
    clip = audio[start:end]
    edge_bounds(clip)
    return clip, (0, len(clip)), start


def preview_references(paths, max_seconds, transcript, selections=None):
    """Inspect finite, contiguous excerpts. Neither user files nor profiles are written."""
    if transcript is not None and not isinstance(transcript, str):
        raise ValueError("Transcript must be text.")
    if selections is not None and (not isinstance(selections, list) or len(selections) != len(paths)):
        raise ValueError("Supply boundaries for each recording.")
    originals, previews, details = [], [], []
    for i, path in enumerate(paths):
        transcribed = i == 0 and bool(transcript and transcript.strip())
        limit = 30 if transcribed else max_seconds if i == 0 else DEFAULT_CLONE_SECONDS
        audio, _ = read_reference(path, MAX_CLONE_SECONDS)
        selection = selections[i] if selections else None
        later_excerpt = False
        if selection is not None:
            clip, _, offset = reference_selection(path, limit, selection=selection)
            bounds = offset, offset + len(clip)
        else:
            stop = min(len(audio), round(limit * SAMPLE_RATE))
            bounds = (0, stop)
            if not transcribed or len(audio) <= stop:
                try:
                    bounds = edge_bounds(audio[:stop])
                except ValueError:
                    # Offer a later contiguous window when the opening contains no clear speech.
                    start, _, _, _ = activity(audio)
                    left = max(0, min(start - SAMPLE_RATE // 5, len(audio) - stop))
                    a, b = edge_bounds(audio[left:left + stop])
                    bounds = left + a, left + b
                    later_excerpt = left > 0
        clip = audio[slice(*bounds)]
        start, end, pauses, quiet = activity(clip)
        warnings = []
        if np.count_nonzero(np.abs(audio) >= .999) >= 3:
            warnings.append("Possible clipping. Listen for distortion.")
        if end - start < 4 * SAMPLE_RATE:
            warnings.append("Too short to estimate typical pauses.")
        if any(np.array_equal(other, audio) for other in originals):
            warnings.append("This recording duplicates an earlier clip.")
        if transcribed and len(audio) > limit * SAMPLE_RATE:
            warnings.append("Select an excerpt of at most 30 seconds and confirm its exact words.")
        originals.append(audio)
        previews.append(clip)
        details.append(dict(bounds=list(bounds), samples=len(audio), rate=SAMPLE_RATE,
                            limit_samples=round(limit * SAMPLE_RATE),
                            audible_seconds=round((end - start) / SAMPLE_RATE, 2),
                            pauses=pauses, quiet_seconds=quiet, warnings=warnings, later_excerpt=later_excerpt))
    checks = voice_match.review_references(originals, [d["bounds"] for d in details], transcript,
                                          [d["limit_samples"] for d in details], selections)
    for i, (info, original) in enumerate(zip(details, originals)):
        check = checks[i] if checks else {}
        if "bounds" in check:
            info["bounds"] = check.pop("bounds")
            previews[i] = original[slice(*info["bounds"])]
        if (check.get("lost_words") and (not selections or selections[i] is None)
                and not info["later_excerpt"]):
            limit = info["limit_samples"]
            conservative = original[:limit]
            info["bounds"] = [0, len(conservative)]
            previews[i] = conservative
            check["warnings"].append("The suggested trim changed the recognized words. The edges were restored.")
            check["heard"] = check["original_words"]
            check["wpm"] = speech_pace.reference_wpm(check["heard"], conservative, SAMPLE_RATE)
        info["warnings"].extend(check.pop("warnings", []))
        info.update(check)
        clip = previews[i]
        start, end, pauses, quiet = activity(clip)
        info.update(audible_seconds=round((end - start) / SAMPLE_RATE, 2), pauses=pauses, quiet_seconds=quiet)
    return details, previews


def build_voice(engine: CaramelEngine, reference: str | Path, name: str,
                checkpoint: Path = DEFAULT_CHECKPOINT, max_seconds: float = DEFAULT_CLONE_SECONDS,
                enable_match: bool = False, *, transcript=None, extra_references=(),
                review_transcript=False, selections=None, selection_info=None) -> Dict[str, object]:
    """Build a voice with optional continuation, reference pace and speaker matching."""
    name = safe_name(name)
    if transcript is not None and not isinstance(transcript, str):
        raise ValueError("Transcript must be text.")
    transcript = (transcript.strip() or None) if transcript is not None else None
    if transcript is not None:
        if len(transcript) > 600:
            raise ValueError("Enter the exact reference transcript (1–600 characters).")
        max_seconds = 30
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"the AudioVAE checkpoint isn't at {checkpoint}. See the README download command."
        )
    if not isinstance(extra_references, (tuple, list)) or len(extra_references) > 3:
        raise ValueError("Choose up to three additional recordings.")
    if selections is not None and (not isinstance(selections, list) or len(selections) != len(extra_references) + 1):
        raise ValueError("Supply boundaries for each recording.")
    clips, trimmed = [], []
    for i, path in enumerate([reference, *extra_references]):
        limit = max_seconds if i == 0 else DEFAULT_CLONE_SECONDS
        wave, (start, end), offset = reference_selection(
            path, limit, transcribed=(i == 0 and transcript is not None),
            selection=selections[i] if selections is not None else None)
        clips.append(wave)
        trimmed.append(wave[start:end])
        if selection_info is not None:
            selection_info.append([offset + start, offset + end])
        if sum(map(len, clips)) > MAX_CLONE_SECONDS * SAMPLE_RATE:
            raise ValueError("Choose recordings totaling at most 60 seconds of selected audio.")
    # Recognition benefits from the original margins, including quiet consonants.
    analysis = voice_match.analyze_references(clips, transcript, enable_match)
    if "suggestion" in analysis:
        if review_transcript:
            raise TranscriptMismatch(analysis["suggestion"])
        warnings.warn("Local speech recognition differs from the supplied transcript. Using your wording.")
    patch = engine.patch_size
    encoder = _encoder(checkpoint)
    # Encode separately so each clip starts with fresh causal state. Only the
    # primary clip belongs to the transcribed continuation.
    latents = [encode_audio(encoder, clip, patch) for clip in trimmed]
    lengths = [x.shape[1] // patch for x in latents]
    patches = mx.concatenate(latents, axis=1).reshape(1, -1, patch, engine.feat_dim)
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
    if len(lengths) > 1:
        tensors[f"{name}.lengths"] = mx.array(lengths, dtype=mx.int32)
    if transcript is not None:
        audio = trimmed[0]
        prompt = encode_audio(encoder, audio, patch, continuation=True) if len(audio) % (patch * HOP) else latents[0]
        tensors[f"{name}.prompt"] = prompt.reshape(1, lengths[0], patch, engine.feat_dim).astype(mx.bfloat16)
        tensors[f"{name}.transcript"] = mx.array(list(transcript.encode()), dtype=mx.uint8)
    wpm = analysis.get("wpm")
    if not wpm and transcript:
        wpm = speech_pace.reference_wpm(transcript, clips[0], SAMPLE_RATE)
    if wpm:
        tensors[f"{name}.wpm"] = mx.array([wpm], dtype=mx.int32)
    if enable_match:
        for field in ("speaker", "delivery"):
            tensors[f"{name}.{field}"] = mx.array(analysis[field], dtype=mx.float32)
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
                 enable_match: bool = False, *, transcript=None, extra_references=(),
                 review_transcript=False, selections=None) -> Path:
    """Build and save a voice in one call, for the web server's model thread."""
    _new_profile_path(name)
    tensors = build_voice(engine, reference, name, checkpoint, max_seconds, enable_match,
                          transcript=transcript, extra_references=extra_references, review_transcript=review_transcript,
                          selections=selections)
    return save_voice(engine, tensors, name)


def main() -> None:
    p = argparse.ArgumentParser(description="Turn a reference recording into a Caramel-2 voice.")
    p.add_argument("reference", nargs="?", help="Clean mono/stereo recording of the speaker (8–384 kHz).")
    p.add_argument("--transcript", help="Exact words spoken in the complete reference recording.")
    p.add_argument("--extra-reference", action="append", default=[], metavar="WAV",
                   help="Additional clip of the same speaker, up to three, first 12 seconds each.")
    p.add_argument("--name", help="Name for the new voice.")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                   help="VoxCPM2 audiovae.safetensors (default: weights/audiovae.safetensors).")
    p.add_argument("--max-seconds", type=float, default=DEFAULT_CLONE_SECONDS,
                   help="Reference length from 1 to 60 seconds (default 12).")
    p.add_argument("--dry-run", action="store_true", help="Build the profile without saving it.")
    p.add_argument("--preview", action="store_true", help="Report proposed reference boundaries without building a voice.")
    p.add_argument("--excerpt", type=float, nargs=2, metavar=("START", "END"),
                   help="Select the main recording interval in seconds. Transcribe only that excerpt.")
    p.add_argument("--enable-match", action="store_true", help="Save a speaker vector for Caramel voice matching.")
    p.add_argument("--list", action="store_true", help="List available voices and exit.")
    args = p.parse_args()
    if args.list:
        print("\n".join(discover_voices()))
        return
    if not args.reference or (not args.name and not args.preview):
        p.error("provide a reference recording and --name, or use --preview")
    if not args.preview and not args.checkpoint.exists():
        p.error(f"the AudioVAE checkpoint isn't at {args.checkpoint}. See the README download command.")
    if not 1 <= args.max_seconds <= MAX_CLONE_SECONDS:
        p.error("--max-seconds must be between 1 and 60")
    try:
        selections = None
        if args.excerpt:
            selections = [[round(t * SAMPLE_RATE) for t in args.excerpt], *[None] * len(args.extra_reference)]
        if len(args.extra_reference) > 3:
            raise ValueError("Choose up to three additional recordings.")
        if args.preview:
            details, _ = preview_references([args.reference, *args.extra_reference],
                                            args.max_seconds, args.transcript, selections)
            print(json.dumps(details, indent=2))
            return
        name = _new_profile_path(args.name).stem
        engine = CaramelEngine()
        tensors = build_voice(engine, args.reference, name, args.checkpoint, args.max_seconds, args.enable_match,
                              transcript=args.transcript, extra_references=args.extra_reference,
                              selections=selections)
        if args.dry_run:
            _validated_profile(tensors, name)
            print({k: tuple(v.shape) for k, v in tensors.items()})
            return
        path = save_voice(engine, tensors, name)
    except (ValueError, OSError, RuntimeError, OverflowError) as exc:
        p.error(str(exc))
    print(f"Saved voice {name!r} to {path}")
    print(f"Try: .venv/bin/python caramel.py --voice {name} \"Hello there.\"")


if __name__ == "__main__":
    main()

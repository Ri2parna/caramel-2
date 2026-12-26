"""Pinned evaluation models and offline measurements. Only --download uses the network."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv-eval" / "bin" / "python"
MODELS = ROOT / "weights" / "evaluation"
ECAPA = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
WHISPER = "3d3d5dee26484f91867d81cb899cfcf72b96be6c"
FILES = [
    ("speechbrain/spkrec-ecapa-voxceleb", ECAPA, ("embedding_model.ckpt",)),
    ("Systran/faster-whisper-base.en", WHISPER, ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")),
]
RATE = 16000


def ready():
    return all((MODELS / name).is_file() for _, _, names in FILES for name in names)


def worker_ready():
    return PYTHON.is_file() and ready()


def download():
    from huggingface_hub import hf_hub_download
    for repo, revision, files in FILES:
        for filename in files:
            print("Downloading", filename, flush=True)
            hf_hub_download(repo, filename, revision=revision, local_dir=MODELS)


def word_errors(expected, observed):
    """Word edit distance with insertions, deletions and substitutions."""
    a, b = expected.split(), observed.split()
    row = list(range(len(b) + 1))
    for i, token in enumerate(a, 1):
        prev, row = row, [i]
        for j, other in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j-1] + (token != other)))
    return row[-1]


def activity(audio, rate=RATE):
    """20 ms RMS frames. Exclude leading/trailing quiet and count gaps >= 200 ms."""
    frame = rate // 50
    frames = np.pad(audio, (0, -len(audio) % frame)).reshape(-1, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = np.flatnonzero(rms > max(1e-6, np.percentile(rms, 95) * 0.05))
    if not active.size:
        raise ValueError("No audible speech detected.")
    gaps = np.diff(active) - 1
    pauses = gaps[gaps >= 10]
    return (int(active[0]) * frame, min(len(audio), int(active[-1] + 1) * frame),
            len(pauses), round(float(pauses.sum()) * 0.02, 2))


def write_clip(path, audio):
    # All sources get the same playback format, trim and volume treatment.
    start, end, _, _ = activity(audio)
    if end - start < RATE // 4:
        raise ValueError("Too little audible speech. Please choose a longer clip.")
    audio = audio[start:end]
    gain = min(0.1 / np.sqrt(np.mean(audio ** 2)), 0.98 / np.max(np.abs(audio)))
    sf.write(path, audio * gain, RATE, subtype="PCM_16")


def pitch(audio):
    import parselmouth
    if len(audio) < RATE // 10:
        return [None] * 3
    track = parselmouth.Sound(audio, RATE).to_pitch(
        time_step=0.01, pitch_floor=65, pitch_ceiling=500).selected_array["frequency"]
    voiced = track[track > 0]
    if len(voiced) < 5:
        return [None] * 3
    return np.percentile(voiced, [10, 50, 90]).round(1).tolist()


def speaker_encoder():
    # SpeechBrain VoxCeleb feature settings. Only load the embedding weights.
    import torch
    from speechbrain.lobes.features import Fbank
    from speechbrain.processing.features import InputNormalization
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    torch.set_num_threads(4)
    bank = Fbank(n_mels=80).eval()
    norm = InputNormalization(norm_type="sentence", std_norm=False).eval()
    model = ECAPA_TDNN(input_size=80, channels=[1024, 1024, 1024, 1024, 3072],
                       kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                       attention_channels=128, lin_neurons=192)
    model.load_state_dict(torch.load(MODELS / "embedding_model.ckpt", map_location="cpu", weights_only=True))
    model.eval()

    @torch.inference_mode()
    def embed(audio):
        features = norm(bank(torch.from_numpy(audio[None])), torch.ones(1))
        vector = model(features).flatten().numpy()
        return vector / np.linalg.norm(vector)
    return embed


def speech_recognizer():
    from faster_whisper import WhisperModel
    from whisper_normalizer.english import EnglishTextNormalizer
    normalize = EnglishTextNormalizer()
    recognizer = WhisperModel(str(MODELS), device="cpu", compute_type="int8",
                              cpu_threads=4, local_files_only=True)
    return recognizer, normalize


def transcribe(recognizer, audio):
    segments, _ = recognizer.transcribe(audio, language="en", beam_size=3, condition_on_previous_text=False)
    return "".join(seg.text for seg in segments).strip()


def measure(rows):
    embed = speaker_encoder()
    recognizer, normalize = speech_recognizer()
    held_out = {}
    for row in rows:
        audio, sr = sf.read(row["id"] + ".wav", dtype="float32")
        if sr != RATE:
            from scipy.signal import resample_poly
            audio = resample_poly(audio, RATE, sr)
        start, end, pauses, quiet = activity(audio)
        audio = audio[start:end]
        if len(audio) < RATE // 4:
            raise ValueError("Too little audible speech to evaluate.")
        vector = embed(audio)
        if row["kind"] == "reference":
            reference = vector
            continue
        if row["kind"] == "real":
            held_out[row["line"]] = vector
        elif row["line"] in held_out:
            row["matched"] = round(float(held_out[row["line"]] @ vector), 4)
        transcript = transcribe(recognizer, audio)
        expected = normalize(row["text"])
        words = len(expected.split())
        if not words:
            raise ValueError("Use an English sentence with spoken words.")
        seconds = len(audio) / RATE
        row.update(transcript=transcript, errors=word_errors(expected, normalize(transcript)),
                   words=words, seconds=round(seconds, 2), wpm=round(words * 60 / seconds),
                   pauses=pauses, quiet=quiet, pitch=pitch(audio),
                   similarity=round(float(reference @ vector), 4))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download", action="store_true", help="Download the pinned evaluation weights.")
    mode.add_argument("--measure", action="store_true", help="Read a Studio evaluation job from stdin.")
    args = parser.parse_args()
    if args.download:
        download()
        return

    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    rows = measure(json.load(sys.stdin))
    Path("measurements.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()

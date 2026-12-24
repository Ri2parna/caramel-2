"""Optional local four-take selection. Only the worker imports Torch and Whisper."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import evaluation_models
import speech_pace
from evaluation_metrics import RATE, activity, speaker_encoder, speech_recognizer, transcribe, word_errors, write_clip

PYTHON = Path(__file__).resolve().parent / ".venv-eval" / "bin" / "python"
TAKES = 4


def ready():
    return PYTHON.is_file() and evaluation_models.ready()


def require_ready():
    if not ready():
        raise ValueError("Voice match requires the optional voice evaluation setup in the README.")


def _run(folder, groups):
    require_ready()
    # Load the CPU models while the caller produces the takes on the GPU.
    with subprocess.Popen([str(PYTHON), str(Path(__file__).resolve())], cwd=folder,
                          stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          text=True, env=dict(os.environ, HF_HUB_OFFLINE="1",
                                              HF_HUB_DISABLE_TELEMETRY="1")) as worker:
        try:
            jobs = list(groups)
            _, errors = worker.communicate(json.dumps(jobs), timeout=180 + 120 * len(jobs))
        except BaseException:
            worker.kill()
            raise
    if worker.returncode:
        print(errors, file=sys.stderr)
        raise ValueError("Voice matching failed. Check the evaluation setup and the reference audio.")
    return json.loads((folder / "result.json").read_text())


def enrollment(audio):
    """Keep just a normalized speaker vector in a Caramel profile."""
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        write_clip(folder / "reference.wav", audio)
        return np.array(_run(folder, []), dtype=np.float32)


def estimate_reference_pace(audio):
    """Use the optional local recognizer without saving a transcript in the profile."""
    if not ready() or len(audio) < 2 * RATE:
        return None
    try:
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_clip(folder / "pace.wav", audio)
            return _run(folder, [])
    except (OSError, ValueError, subprocess.SubprocessError):
        # Audio-only cloning must also work with a partial evaluation setup.
        return None


def select(profile, groups, rate, target=None):
    """Rank each (script, waveforms) group, returning the original full-rate winners."""
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        np.save(folder / "speaker.npy", profile["speaker"], allow_pickle=False)
        candidates = {}

        def prepare():
            for i, (text, waves) in enumerate(groups):
                names = []
                for j, wave in enumerate(waves):
                    name = f"{i}-{j}.wav"
                    try:
                        write_clip(folder / name, resample_poly(wave, RATE, rate))
                    except ValueError:
                        continue  # Skip a silent or unusably short take.
                    names.append(name)
                    candidates[name] = wave
                if not names:
                    raise ValueError("No usable take for voice matching. Try a different seed.")
                yield text, names, target

        winners = _run(folder, prepare())
        return [candidates[name] for name in winners]


def read_clip(path):
    wave, rate = sf.read(path, dtype="float32")
    if rate != RATE:
        raise ValueError("Invalid voice match sample rate.")
    start, end, _, _ = activity(wave)
    return wave[start:end]


def score(audio, expected, reference, embed, recognizer, normalize):
    transcript = transcribe(recognizer, audio)
    errors = word_errors(expected, normalize(transcript))
    similarity = float(embed(audio) @ reference)
    return errors, -similarity


def _worker():
    if Path("pace.wav").is_file():
        audio = read_clip("pace.wav")
        recognizer, _ = speech_recognizer()
        return speech_pace.reference_wpm(transcribe(recognizer, audio), audio, RATE)
    embed = speaker_encoder()
    if not Path("speaker.npy").is_file():
        # Enrollment needs only the speaker encoder.
        return embed(read_clip("reference.wav")).tolist()
    reference = np.load("speaker.npy", allow_pickle=False)
    # Wait for the list of finished recordings only after both models are ready.
    recognizer, normalize = speech_recognizer()
    groups = json.load(sys.stdin)
    winners = []
    for text, names, target in groups:
        expected = normalize(text)
        clips = [read_clip(name) for name in names]
        scores = [score(clip, expected, reference, embed, recognizer, normalize) for clip in clips]
        best = min(range(len(names)), key=scores.__getitem__)
        words = speech_pace.word_count(text)
        if target and words >= speech_pace.MIN_WORDS:
            # Only break close speaker matches with equal word error counts.
            errors, neg_sim = scores[best]
            close = [i for i, (err, negative) in enumerate(scores)
                     if err == errors and negative <= neg_sim + 0.025]

            def rank(i):
                wpm = 60 * words * RATE / len(clips[i])  # read_clip already trimmed the edges
                return scores[i][1] + 0.1 * speech_pace.distance(wpm, target)

            best = min(close, key=rank)
        winners.append(names[best])
    return winners


if __name__ == "__main__":
    Path("result.json").write_text(json.dumps(_worker(), allow_nan=False))

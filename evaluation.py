"""Local evaluation runs. MLX stays on the Studio model thread."""
import base64
import io
import json
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from caramel import ROOT, STYLES, VOICES, _validated_profile
from evaluation_metrics import RATE, write_clip
import evaluation_models as models
from voice_clone import build_voice

RUNS = ROOT / "evaluations"
PYTHON = ROOT / ".venv-eval" / "bin" / "python"
MAX_BODY = 64 * 1024**2
ID = r"[a-f0-9]{32}"
SEEDS = (697, 701, 705)  # Four candidates per seed, without overlap.
_lock = threading.Lock()
_writing = threading.Lock()
progress = ""


def ready():
    return PYTHON.is_file() and models.ready() and (ROOT / "weights/audiovae.safetensors").is_file()


def _clip(data, limit, label):
    try:
        with sf.SoundFile(io.BytesIO(base64.b64decode(data, validate=True))) as f:
            if f.channels > 2 or not 8000 <= f.samplerate <= 192000:
                raise ValueError(f"{label} needs mono or stereo audio at 8–192 kHz.")
            if not 1 <= f.frames / f.samplerate <= limit:
                raise ValueError(f"{label} must be 1–{limit} seconds long.")
            audio = f.read(frames=f.samplerate * limit, dtype="float32", always_2d=True).mean(axis=1)
            if f.samplerate != RATE:
                audio = resample_poly(audio, RATE, f.samplerate)
    except (sf.SoundFileError, TypeError) as exc:
        raise ValueError(f"Cannot read {label}. Try WAV or FLAC.") from exc
    if not np.isfinite(audio).all() or np.ptp(audio) < 1e-4:
        raise ValueError(f"{label} is silent or invalid.")
    return audio


def _write_clip(folder, row, audio):
    write_clip(folder / (row["id"] + ".wav"), audio)


def _row(kind, **kwargs):
    return dict(id=secrets.token_hex(16), kind=kind, **kwargs)


def _prepare(folder, req):
    if "qwen_transcript" in req:
        raise ValueError("Qwen comparison is no longer supported.")
    lines, count = req.get("lines"), req.get("seeds", 2)
    if not isinstance(lines, list) or not 1 <= len(lines) <= 6:
        raise ValueError("Add 1–6 test sentences.")
    if type(count) is not int or not 1 <= count <= len(SEEDS):
        raise ValueError("Choose 1–3 seeds.")
    transcript = req.get("transcript")
    if transcript is not None and not isinstance(transcript, str):
        raise ValueError("Transcript must be text.")
    transcript = transcript.strip() or None if transcript is not None else None
    if transcript is not None and len(transcript) > 600:
        raise ValueError("The reference transcript must be at most 600 characters.")
    limit = 30 if transcript else 60
    reference = _clip(req.get("reference"), limit, "Reference")
    sf.write(folder / "input.wav", reference, RATE, subtype="FLOAT")
    rows = [_row("reference", seconds=round(len(reference) / RATE, 3))]
    _write_clip(folder, rows[0], reference)
    for i, line in enumerate(lines, 1):
        text, style = line.get("text", "").strip(), line.get("style", "normal")
        if not re.search("[a-zA-Z]", text) or len(text) > 240 or style not in STYLES:
            raise ValueError(f"Check the English text and tone for sentence {i}.")
        audio = _clip(line.get("audio"), 30, f"Recording {i}")
        if np.array_equal(reference[:len(audio)], audio[:len(reference)]):
            raise ValueError("Use a separate recording for testing, different from the cloning reference.")
        common = dict(line=i, text=text, style=style)
        real = _row("real", **common)
        _write_clip(folder, real, audio)
        rows.append(real)
        rows.extend(_row("clone", seed=seed, **common) for seed in SEEDS[:count])
        rows.extend(_row(voice, seed=SEEDS[0], **common) for voice in VOICES)
    return rows


def _generate(engine, folder, rows, transcript=None, match=False):
    global progress
    voice = "eval-" + secrets.token_hex(16)
    progress = "Encoding the reference"
    tensors = build_voice(engine, folder / "input.wav", voice, max_seconds=60, enable_match=match, transcript=transcript)
    (folder / "input.wav").unlink()
    engine.voices[voice] = _validated_profile(tensors, voice)
    previous = engine._last_render
    try:
        engine._last_render = None
        jobs = [r for r in rows if "seed" in r]
        for i, row in enumerate(jobs, 1):
            progress = f"Generating clip {i} of {len(jobs)}"
            speaker = voice if row["kind"] == "clone" else row["kind"]
            path, _, _ = engine.generate(row["text"], voice=speaker, style=row["style"],
                                         seed=row["seed"], steps=16, best_of=4, output=folder / "output.wav",
                                         match=match and row["kind"] == "clone")
            audio, sr = sf.read(path, dtype="float32")
            _write_clip(folder, row, resample_poly(audio, RATE, sr))
            path.unlink()
    finally:
        engine.voices.pop(voice, None)
        engine._last_render = previous


def run(server, req):
    global progress
    if not ready():
        raise ValueError("Install the evaluation dependencies and weights using the README.")
    if not _lock.acquire(blocking=False):
        raise ValueError("Another evaluation is already running.")
    try:
        progress = "Checking recordings"
        RUNS.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
            folder = Path(tmp)
            rows = _prepare(folder, req)
            match = req.get("match") is True
            server.model.submit(_generate, server.engine, folder, rows, req.get("transcript"), match).result()
            progress = "Measuring voices and transcribing speech"
            result = subprocess.run([str(PYTHON), str(ROOT / "evaluation_metrics.py")], cwd=folder,
                                    input=json.dumps(rows), text=True, capture_output=True, timeout=900)
            if result.returncode:
                print(result.stderr, file=sys.stderr)
                raise ValueError("Measurement failed. Check the Studio terminal and evaluation setup.")
            metrics = folder / "measurements.json"
            rows = json.loads(metrics.read_text())
            metrics.unlink()
            key = secrets.token_hex(16)
            report = dict(id=key, created=time.time(), name=str(req.get("name", "")).strip()[:60] or "Voice test",
                          models=dict(ecapa=models.ECAPA, whisper=models.WHISPER),
                          settings=dict(steps=16, best_of=4, match=match), rows=rows, listeners=[])
            (folder / "report.json").write_text(json.dumps(report))
            folder.rename(RUNS / key)
            return {"id": key}
    finally:
        progress = ""
        _lock.release()


def _folder(key):
    if not isinstance(key, str) or not re.fullmatch(ID, key):
        raise ValueError("Invalid evaluation ID.")
    folder = RUNS / key
    if folder.is_symlink() or not (folder / "report.json").is_file() or (folder / "report.json").is_symlink():
        raise ValueError("Evaluation unavailable.")
    return folder


def report(key):
    return json.loads((_folder(key) / "report.json").read_text())


def history():
    items = []
    for path in RUNS.glob("*/report.json"):
        try:
            data = report(path.parent.name)
            if data["id"] != path.parent.name:
                continue
            rows = data["rows"]
            means = {k: round(float(np.mean([r["similarity"] for r in rows if r["kind"] == k])), 4)
                     for k in ("real", "clone", *VOICES) if any(r["kind"] == k for r in rows)}
            items.append(dict(id=data["id"], name=data["name"], created=data["created"],
                              seconds=rows[0]["seconds"], means=means, listeners=len(data["listeners"])))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return dict(ready=ready(), items=sorted(items, key=lambda r: -r["created"]))


def blind(key):
    rows = report(key)["rows"]
    clips = [dict(id=r["id"], text=r["text"]) for r in rows[1:]]
    secrets.SystemRandom().shuffle(clips)
    return dict(reference=rows[0]["id"], clips=clips)


def rate(key, ratings):
    with _writing:
        data = report(key)
        expected = {r["id"] for r in data["rows"][1:]}
        if not isinstance(ratings, dict) or set(ratings) != expected or not all(
            isinstance(scores, list) and len(scores) == 3 and
            all(type(x) is int and 1 <= x <= 5 for x in scores) for scores in ratings.values()
        ):
            raise ValueError("Rate all three qualities for every clip from 1 to 5.")
        data["listeners"].append(ratings)
        temp = _folder(key) / "report.tmp"
        temp.write_text(json.dumps(data))
        temp.replace(temp.with_suffix(".json"))
        return {"saved": True}


def delete(key):
    with _writing:
        if report(key).get("id") != key:
            raise ValueError("Invalid evaluation record.")
        shutil.rmtree(_folder(key))
    return {"deleted": True}


def audio_path(key, clip):
    path = _folder(key) / (clip + ".wav")
    if not re.fullmatch(ID, clip) or path.is_symlink() or not path.is_file():
        raise ValueError("Clip unavailable.")
    return path

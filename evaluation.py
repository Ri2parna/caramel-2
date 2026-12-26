"""Local evaluation runs. MLX stays on the Studio model thread."""
import base64
import hashlib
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
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly

from caramel import ROOT, SAMPLE_RATE, STYLES, VOICES, _validated_profile
import caramel
import evaluation_models as models
from voice_clone import build_voice, safe_name

RUNS = ROOT / "evaluations"
MAX_BODY = 64 * 1024**2
ID = r"[a-f0-9]{32}"
SEEDS = (697, 701, 705)  # Four candidates per seed, without overlap.
_lock = threading.Lock()
_writing = threading.Lock()
progress = ""


def ready():
    return models.worker_ready() and (ROOT / "weights/audiovae.safetensors").is_file()


def _clip(data, limit, label, *, playback=None):
    try:
        with sf.SoundFile(io.BytesIO(base64.b64decode(data, validate=True))) as f:
            if f.channels > 2 or not 8000 <= f.samplerate <= 192000:
                raise ValueError(f"{label} needs mono or stereo audio at 8–192 kHz.")
            if not 1 <= f.frames / f.samplerate <= limit:
                raise ValueError(f"{label} must be 1–{limit} seconds long.")
            audio = f.read(frames=f.samplerate * limit, dtype="float32", always_2d=True).mean(axis=1)
            if playback:
                if not np.isfinite(audio).all():
                    raise ValueError(f"{label} contains invalid samples.")
                sf.write(playback, audio, f.samplerate, subtype="PCM_24")
            if f.samplerate != models.RATE:
                audio = resample_poly(audio, models.RATE, f.samplerate)
    except (sf.SoundFileError, TypeError) as exc:
        raise ValueError(f"Cannot read {label}. Try WAV or FLAC.") from exc
    if not np.isfinite(audio).all() or np.ptp(audio) < 1e-4:
        raise ValueError(f"{label} is silent or invalid.")
    return audio


def _write_clip(folder, row, audio):
    models.write_clip(folder / (row["id"] + ".wav"), audio)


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
    diagnostic = req.get("diagnostic") is True
    limit = 30 if transcript else 60
    reference_row = _row("reference")
    reference = _clip(req.get("reference"), limit, "Reference",
                      playback=folder / (reference_row["id"] + ".wav") if diagnostic else None)
    extras = req.get("extra_references", []) if diagnostic else []
    if not isinstance(extras, list) or len(extras) > 3:
        raise ValueError("Choose up to three additional recordings.")
    references = [reference, *[_clip(data, 12, "Additional reference") for data in extras]]
    if sum(map(len, references)) > 60 * models.RATE:
        raise ValueError("Use at most 60 seconds of reference recordings.")
    for i, clip in enumerate(references[1:]):
        sf.write(folder / f"extra{i}.wav", clip, models.RATE, subtype="FLOAT")
    sf.write(folder / "input.wav", reference, models.RATE, subtype="FLOAT")
    reference_row["seconds"] = round(len(reference) / models.RATE, 3)
    rows = [reference_row]
    if not diagnostic:
        _write_clip(folder, reference_row, reference)
    for i, line in enumerate(lines, 1):
        if not isinstance(line, dict) or not isinstance(line.get("text"), str):
            raise ValueError(f"Enter text for sentence {i}.")
        text, style = line["text"].strip(), line.get("style", "normal")
        if not re.search("[a-zA-Z]", text) or len(text) > 240 or style not in STYLES:
            raise ValueError(f"Check the English text and tone for sentence {i}.")
        common = dict(line=i, text=text, style=style)
        if line.get("audio") or not diagnostic:
            real = _row("real", **common)
            path = folder / (real["id"] + ".wav")
            audio = _clip(line.get("audio"), 30, f"Recording {i}", playback=path if diagnostic else None)
            if any(np.array_equal(clip[:len(audio)], audio[:len(clip)]) for clip in references):
                raise ValueError("Use a separate recording for testing, different from the cloning reference.")
            if not diagnostic:
                _write_clip(folder, real, audio)
            rows.append(real)
        if diagnostic and line.get("control"):
            control = _row("control", **common)
            audio = _clip(line["control"], 30, f"Different-speaker recording {i}",
                          playback=folder / (control["id"] + ".wav"))
            if any(np.array_equal(clip[:len(audio)], audio[:len(clip)]) for clip in references):
                raise ValueError("Use a separate recording for the different-speaker control.")
            rows.append(control)
        rows.extend(_row("clone", seed=seed, **common) for seed in SEEDS[:count])
        if not diagnostic:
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
            _write_clip(folder, row, resample_poly(audio, models.RATE, sr))
            path.unlink()
    finally:
        engine.voices.pop(voice, None)
        engine._last_render = previous


def _diagnose(engine, folder, rows, req):
    global progress
    names = req.get("profiles", [])
    if not isinstance(names, list) or len(names) > 2:
        raise ValueError("Choose up to two saved profiles.")
    names = list(dict.fromkeys(safe_name(name) for name in names))
    available = engine.refresh_voices()
    if any(name not in available or name in VOICES for name in names):
        raise ValueError("Choose an available custom voice.")
    profile_info = {}
    source_paths = [folder / "input.wav", *sorted(folder.glob("extra*.wav"))]
    if names and len(source_paths) > 1:
        raise ValueError("Additional reference recordings are used when building a temporary clone.")
    references = []
    for path in source_paths:
        with sf.SoundFile(path) as audio:
            references.append(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   samples=audio.frames, rate=audio.samplerate))
    temp_name = None
    try:
        if not names:
            temp_name = "eval-" + secrets.token_hex(16)
            progress = "Encoding the reference"
            selection_info = []
            tensors = build_voice(engine, source_paths[0], temp_name, max_seconds=60,
                                  enable_match=True, transcript=req.get("transcript"),
                                  extra_references=source_paths[1:], selection_info=selection_info,
                                  selections=req.get("selections"))
            for clip, offsets in zip(references, selection_info):
                clip["encoded_samples"] = offsets
            engine.voices[temp_name] = _validated_profile(tensors, temp_name)
            names = [temp_name]
        for name in names:
            profile = engine.voices[name]
            profile_info[name] = dict(
                label="Temporary clone" if name == temp_name else name,
                sha256=None if name == temp_name else hashlib.sha256(
                    (caramel.VOICE_DIR / f"{name}.safetensors").read_bytes()).hexdigest(),
                transcribed="prompt" in profile, matching="speaker" in profile,
                reference_wpm=profile.get("wpm"))
        jobs = [r for r in rows if r["kind"] == "clone"]
        results = [r for r in rows if r["kind"] != "clone"]
        groups = []
        for job in jobs:
            for name in names:
                progress = f"Comparing takes for batch {len(groups) + 1} of {len(jobs) * len(names)}"
                take = engine.compare_takes(job["text"], name, job["seed"], job["style"])
                group = dict(id=_row("group")["id"], profile=name, line=job["line"],
                             seed=job["seed"], render_seconds=take["render_seconds"],
                             seconds=take["seconds"], attempts=[], default=None, match=None)
                for n, (wave, stopped) in enumerate(zip(take["waves"], take["stopped"])):
                    row = _row("clone", line=job["line"], text=job["text"], style=job["style"],
                               group=group["id"], seed=job["seed"] + n)
                    attempt = dict(id=row["id"], seed=row["seed"], stopped=bool(stopped),
                                   default=take["default_scores"].get(n),
                                   match=take["match_scores"].get(n))
                    path = folder / (row["id"] + ".wav")
                    try:
                        if not len(wave) or not np.isfinite(wave).all():
                            raise ValueError("No usable audio.")
                        start, end, _, _ = models.activity(wave, SAMPLE_RATE)
                        if end - start < SAMPLE_RATE // 4:
                            raise ValueError("Too little audible speech.")
                    except ValueError as exc:
                        attempt["unavailable"] = str(exc)
                    else:
                        sf.write(path, wave, SAMPLE_RATE, subtype="PCM_24")
                        results.append(row)
                    group["attempts"].append(attempt)
                    for selector in ("default", "match"):
                        if take[selector] == n:
                            group[selector] = row["id"]
                groups.append(group)
        settings = dict(profiles=profile_info, references=references, groups=groups,
                        schedule="cosine125_180", pace="natural", steps=16, best_of=4,
                        transcript=req.get("transcript") if temp_name else None)
        return results, settings
    finally:
        if temp_name:
            engine.voices.pop(temp_name, None)
        for path in source_paths:
            path.unlink(missing_ok=True)


def _prepare_listening(folder, rows):
    """Match playback level without changing the pitch, dynamics or pauses."""
    meter = pyln.Meter(SAMPLE_RATE)
    for row in rows:
        path = folder / (row["id"] + ".wav")
        audio, sr = sf.read(path, dtype="float32")
        if sr != SAMPLE_RATE:
            audio = resample_poly(audio, SAMPLE_RATE, sr)
        padded = np.pad(audio, (0, max(0, SAMPLE_RATE // 2 - len(audio))))
        loudness = meter.integrated_loudness(padded)
        gain = 10 ** ((-20 - loudness) / 20) if np.isfinite(loudness) else 1
        peak = np.max(np.abs(audio))
        sf.write(path.with_suffix(".listen.wav"), audio * min(gain, .98 / max(peak, 1e-9)),
                 SAMPLE_RATE, subtype="PCM_24")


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
            diagnostic = req.get("diagnostic") is True
            match = req.get("match") is True
            settings = dict(steps=16, best_of=4, match=match)
            if diagnostic:
                rows, settings = server.model.submit(_diagnose, server.engine, folder, rows, req).result()
            else:
                server.model.submit(_generate, server.engine, folder, rows, req.get("transcript"), match).result()
            progress = "Measuring voices and transcribing speech"
            result = subprocess.run([str(models.PYTHON), str(ROOT / "evaluation_models.py"), "--measure"],
                                    cwd=folder,
                                    input=json.dumps(rows), text=True, capture_output=True, timeout=900)
            if result.returncode:
                print(result.stderr, file=sys.stderr)
                raise ValueError("Measurement failed. Check the Studio terminal and evaluation setup.")
            metrics = folder / "measurements.json"
            rows = json.loads(metrics.read_text())
            metrics.unlink()
            if diagnostic:
                _prepare_listening(folder, rows)
            key = secrets.token_hex(16)
            report = dict(id=key, created=time.time(), name=str(req.get("name", "")).strip()[:60] or "Voice test",
                          models=dict(ecapa=models.ECAPA, whisper=models.WHISPER),
                          version=2 if diagnostic else 1, settings=settings, rows=rows, listeners=[])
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


def _winner_pairs(data, playable):
    by_script = {}
    for group in data["settings"]["groups"]:
        winner = group["match"] or group["default"]
        if winner in playable:
            by_script.setdefault((group["line"], group["seed"]), []).append(winner)
    return {hashlib.sha256("".join(sorted(winners)).encode()).hexdigest()[:32]: winners
            for winners in by_script.values() if len(winners) == 2}


def blind(key):
    data = report(key)
    rows = data["rows"]
    clips = [dict(id=r["id"], text=r["text"]) for r in rows[1:]]
    secrets.SystemRandom().shuffle(clips)
    if data.get("version") == 2:
        by_line = {}
        lookup = {r["id"]: r for r in rows[1:]}
        for clip in clips:
            row = lookup[clip["id"]]
            by_line.setdefault(row["line"], []).append(clip["id"])
        # Groups carry only opaque identifiers, scripts and playback IDs.
        groups = []
        for group in data["settings"]["groups"]:
            ids = {r["id"] for r in group["attempts"]}
            takes = [k for k in by_line.get(group["line"], []) if k in ids]
            if takes:
                groups.append(dict(id=group["id"], takes=takes, text=lookup[takes[0]]["text"]))
        secrets.SystemRandom().shuffle(groups)
        pairs = [dict(id=key, takes=[c["id"] for c in clips if c["id"] in ids],
                      text=lookup[ids[0]]["text"])
                 for key, ids in _winner_pairs(data, lookup).items()]
        secrets.SystemRandom().shuffle(pairs)
        return dict(reference=rows[0]["id"], clips=clips, groups=groups, pairs=pairs)
    return dict(reference=rows[0]["id"], clips=clips)


def rate(key, ratings, preferences=None, pair_preferences=None):
    with _writing:
        data = report(key)
        expected = {r["id"] for r in data["rows"][1:]}
        if not isinstance(ratings, dict) or set(ratings) != expected or not all(
            isinstance(scores, list) and len(scores) == 3 and
            all(type(x) is int and 1 <= x <= 5 for x in scores) for scores in ratings.values()
        ):
            raise ValueError("Rate all three qualities for every clip from 1 to 5.")
        if data.get("version") == 2:
            groups = {g["id"]: expected.intersection(a["id"] for a in g["attempts"])
                      for g in data["settings"]["groups"]}
            groups = {k: ids for k, ids in groups.items() if ids}
            if (not isinstance(preferences, dict) or set(preferences) != set(groups)
                    or any(not isinstance(v, list) or not all(isinstance(i, str) for i in v)
                           or len(v) != len(set(v)) or not set(v) <= groups[k]
                           for k, v in preferences.items())):
                raise ValueError("Choose a favorite, a tie or none for each batch.")
            data.setdefault("preferences", []).append(preferences)
            if pair_preferences is not None:
                pairs = _winner_pairs(data, expected)
                if (not isinstance(pair_preferences, dict) or set(pair_preferences) != set(pairs)
                        or any(v not in [*pairs[k], "tie", "none"] for k, v in pair_preferences.items())):
                    raise ValueError("Choose a preference for each profile pair.")
                data.setdefault("pair_preferences", []).append(pair_preferences)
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


def audio_path(key, clip, *, listening=False):
    if not re.fullmatch(ID, clip):
        raise ValueError("Clip unavailable.")
    path = _folder(key) / (clip + (".listen.wav" if listening else ".wav"))
    if path.is_symlink() or not path.is_file():
        raise ValueError("Clip unavailable.")
    return path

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

import speech_pace
from evaluation_models import (PYTHON, RATE, activity, pitch, speaker_encoder, speech_recognizer,
                               transcribe, word_errors, worker_ready as ready, write_clip)

TAKES = 4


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


def analyze_references(clips, transcript, match):
    """Measure the actual enrollment clips once, without persisting inferred text."""
    if not match and not ready():
        return {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for i, clip in enumerate(clips):
            sf.write(folder / f"source{i}.wav", clip, RATE, subtype="FLOAT")
        job = {"count": len(clips), "transcript": transcript, "match": match}
        (folder / "enroll.json").write_text(json.dumps(job))
        try:
            return _run(folder, [])
        except (OSError, ValueError, subprocess.SubprocessError):
            if match:
                raise
            return {}


def review_references(clips, bounds, transcript, limits, selections):
    if not ready():
        return []
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        job = [dict(bounds=interval, limit=limit, manual=bool(selections and selections[i] is not None),
                    transcript=transcript if i == 0 else None)
               for i, (interval, limit) in enumerate(zip(bounds, limits))]
        for i, clip in enumerate(clips):
            sf.write(folder / f"source{i}.wav", clip, RATE, subtype="FLOAT")
        (folder / "review.json").write_text(json.dumps(job))
        try:
            return _run(folder, [])
        except (OSError, ValueError, subprocess.SubprocessError):
            return []


def _review(job):
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    recognizer, normalize = speech_recognizer()
    embed = speaker_encoder() if len(job) > 1 else None
    rows, vectors = [], []
    for i, item in enumerate(job):
        audio, _ = sf.read(f"source{i}.wav", dtype="float32")
        start, end = item["bounds"]
        limit = item["limit"]
        warnings = []
        regions = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=350))
        if not item["manual"] and not item["transcript"] and len(audio) > limit:
            # End at a speech boundary when it keeps a substantial portion of the budget.
            # Never splice audio or infer transcript offsets from the detector.
            ends = [region["end"] for region in regions
                    if limit * .6 <= region["end"] <= limit and region["end"] > start + RATE // 4]
            if ends and ends[-1] < end:
                end = ends[-1]
            elif not ends:
                warnings.append("The duration limit may cut off a phrase. Check the playback.")
        clip = audio[start:end]
        base = audio[:limit]
        heard = transcribe(recognizer, clip)
        original = heard if start == 0 and end == len(base) else transcribe(recognizer, base)
        lost_words = bool(normalize(original) != normalize(heard))
        # Continuing at an earlier complete utterance can legitimately drop later words.
        # Accept a prefix only when it ends at a detected pause and no transcript was supplied.
        complete_prefix = end < item["bounds"][1] and normalize(original).startswith(normalize(heard) + " ")
        if complete_prefix:
            lost_words = False
        if not heard:
            warnings.append("No words recognized. Listen for speech and background sounds.")
        if item["manual"] and any(
            region["start"] + RATE // 5 < edge < region["end"] - RATE // 5
            for region in regions for edge in (start, end)
        ):
            warnings.append("An edge may cut through speech. Check the first and last words.")
        if item["transcript"] and normalize(item["transcript"]) != normalize(heard):
            warnings.append("The supplied transcript differs from the words recognized in this excerpt.")
        rows.append(dict(bounds=[start, end], heard=heard, original_words=original, lost_words=lost_words,
                         wpm=speech_pace.reference_wpm(heard, clip, RATE), warnings=warnings))
        if embed is not None:
            a, b, _, _ = activity(clip)
            vectors.append(embed(clip[a:b]))
    if vectors:
        for i, row in enumerate(rows):
            similarity = max(float(vectors[i] @ v) for j, v in enumerate(vectors) if i != j)
            if similarity < .25:
                row["warnings"].append("This clip sounds different in the speaker check. Listen for another voice or recording conditions.")
    return rows


def estimate_reference_pace(audio):
    return analyze_references([audio], None, False).get("wpm")


def enrollment(audio):
    return np.asarray(analyze_references([audio], None, True)["speaker"], dtype=np.float32)


def delivery(audio):
    """Pitch percentiles, internal quiet fraction and relative spectral band levels."""
    start, end, _, quiet = activity(audio)
    x = audio[start:end]
    hz = pitch(x)
    # Short phrases cannot establish a characteristic pause pattern.
    pauses = quiet * RATE / len(x) if len(x) >= 4 * RATE else -1.
    frames = x[:len(x) // 320 * 320].reshape(-1, 320)
    power = np.mean(frames ** 2, axis=1)
    voiced = frames[power >= np.percentile(power, 50)]
    spectrum = np.abs(np.fft.rfft(voiced * np.hanning(320), axis=1)) ** 2
    # 50 Hz bins. Relative energy removes dependence on recording volume.
    edges = (2, 10, 20, 40, 80, 140)
    bands = np.array([spectrum[:, a:b].sum() for a, b in zip(edges, edges[1:])])
    levels = 10 * np.log10(np.maximum(bands / max(bands.sum(), 1e-12), 1e-6))
    return np.array([*(hz if hz[1] else [0.] * 3), pauses, *levels], dtype=np.float32)


def _analyze(job):
    rec, normalize = speech_recognizer()
    embed = speaker_encoder() if job["match"] else None
    result, vectors, features = {}, [], []
    words, seconds = 0, 0.
    for i in range(job["count"]):
        audio, _ = sf.read(f"source{i}.wav", dtype="float32")
        text = transcribe(rec, audio)
        supplied = job["transcript"] if i == 0 else None
        if supplied and word_errors(normalize(supplied), normalize(text)):
            result["suggestion"] = text
        start, end, _, _ = activity(audio)
        if supplied or text.strip():
            words += speech_pace.word_count(supplied or text)
            seconds += (end - start) / RATE
        if embed is not None:
            write_clip("normalized.wav", audio)
            clip = read_clip("normalized.wav")
            vectors.append(embed(clip))
            features.append(delivery(clip))
    if words >= 8 and seconds and 80 <= words * 60 / seconds <= 300:
        result["wpm"] = round(words * 60 / seconds)
    if vectors:
        speaker = np.mean(vectors, axis=0)
        result["speaker"] = (speaker / max(float(np.linalg.norm(speaker)), 1e-8)).tolist()
        summary = np.median(features, axis=0)
        pitched = [f[:3] for f in features if f[0] > 0]
        if pitched:
            summary[:3] = np.median(pitched, axis=0)
        reliable = [f[3] for f in features if f[3] >= 0]
        summary[3] = np.median(reliable) if reliable else -1
        result["delivery"] = summary.tolist()
    return result


def delivery_cost(reference, candidate, expressive):
    """Bounded tie-breaker. Never penalize an expressive take for a wider range."""
    timbre = min(float(np.mean(np.abs(reference[4:] - candidate[4:]))) / 6, 1.)
    cost = .016 * timbre
    if reference[0] > 0 and candidate[0] > 0:
        shift = abs(float(np.log2(candidate[1] / reference[1])))
        spread = float(np.log2(reference[2] / reference[0]) - np.log2(candidate[2] / candidate[0]))
        if expressive:
            cost += .009 * min(max(shift - .45, 0.), 1.)
            cost += .012 * min(max(spread - .5, 0.), 1.)
        else:
            cost += .030 * min(max(shift - .15, 0.), 1.)
            cost += .012 * min(abs(spread), 1.)
    if not expressive and min(reference[3], candidate[3]) >= 0:
        cost += .010 * min(abs(float(reference[3] - candidate[3])) * 4, 1.)
    return cost


def select(profile, groups, rate, target=None, *, expressive=False):
    """Rank each (script, waveforms) group, returning the original full-rate winners."""
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        np.save(folder / "speaker.npy", profile["speaker"], allow_pickle=False)
        if "delivery" in profile:
            np.save(folder / "delivery.npy", profile["delivery"], allow_pickle=False)
            if expressive:
                (folder / "expressive").touch()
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


def inspect_takes(profile, text, waves, indices, rate, target, *, expressive):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        np.save(folder / "speaker.npy", profile["speaker"], allow_pickle=False)
        if "delivery" in profile:
            np.save(folder / "delivery.npy", profile["delivery"], allow_pickle=False)
            if expressive:
                (folder / "expressive").touch()
        (folder / "diagnostic").touch()
        names, reasons = [], {}
        for i in indices:
            name = f"{i}.wav"
            try:
                write_clip(folder / name, resample_poly(waves[i], RATE, rate))
            except ValueError:
                reasons[i] = {"reason": "No usable speech"}
            else:
                names.append(name)
        if not names:
            return None, reasons
        report, = _run(folder, [(text, names, target)])
        reasons.update({int(Path(k).stem): v for k, v in report["scores"].items()})
        return int(Path(report["winner"]).stem), reasons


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
    if Path("review.json").is_file():
        return _review(json.loads(Path("review.json").read_text()))
    if Path("enroll.json").is_file():
        return _analyze(json.loads(Path("enroll.json").read_text()))
    # Studio instances started before the update still launch this worker per job.
    if Path("pace.wav").is_file():
        audio = read_clip("pace.wav")
        recognizer, _ = speech_recognizer()
        return speech_pace.reference_wpm(transcribe(recognizer, audio), audio, RATE)
    embed = speaker_encoder()
    if Path("reference.wav").is_file():
        return embed(read_clip("reference.wav")).tolist()
    features = np.load("delivery.npy", allow_pickle=False) if Path("delivery.npy").is_file() else None
    expressive = Path("expressive").is_file()
    reference = np.load("speaker.npy", allow_pickle=False)
    # Wait for the list of finished recordings only after both models are ready.
    recognizer, normalize = speech_recognizer()
    groups = json.load(sys.stdin)
    diagnostic = Path("diagnostic").is_file()
    winners = []
    for text, names, target in groups:
        expected = normalize(text)
        clips = [read_clip(name) for name in names]
        scores = [score(clip, expected, reference, embed, recognizer, normalize) for clip in clips]
        best = min(range(len(names)), key=scores.__getitem__)
        close, costs = [best], {}
        words = speech_pace.word_count(text)
        pace = target and words >= speech_pace.MIN_WORDS
        if features is not None or pace:
            # Only break close speaker matches with equal word error counts.
            errors, neg_sim = scores[best]
            close = [i for i, (err, negative) in enumerate(scores)
                     if err == errors and negative <= neg_sim + (0.045 if features is not None else 0.025)]

            def rank(i):
                wpm = 60 * words * RATE / len(clips[i])  # read_clip already trimmed the edges
                cost = scores[i][1]
                if features is not None:
                    cost += delivery_cost(features, delivery(clips[i]), expressive)
                if pace:
                    delay = .1 * speech_pace.distance(wpm, target)
                    cost += min(delay, .012 if expressive else .025) if features is not None else delay
                if diagnostic:
                    costs[i] = cost
                return cost

            best = min(close, key=rank)
        if diagnostic:
            best_errors = scores[best][0]
            report = {}
            for i, (name, (errors, negative)) in enumerate(zip(names, scores)):
                reason = None
                if errors > best_errors:
                    reason = "More recognized word errors"
                elif i not in close:
                    reason = "Lower speaker similarity"
                report[name] = dict(errors=errors, similarity=-negative, eligible=i in close,
                                    cost=costs.get(i), reason=reason)
            winners.append(dict(winner=names[best], scores=report))
        else:
            winners.append(names[best])
    return winners


if __name__ == "__main__":
    Path("result.json").write_text(json.dumps(_worker(), allow_nan=False))

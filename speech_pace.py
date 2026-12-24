"""Speaking rate estimates and preferences for intact Caramel takes."""
import math
import re

import soundfile as sf

from evaluation_metrics import activity

PACES = ("natural", "relaxed", "brisk", "original")
DEFAULT_WPM = 175
MIN_WORDS = 5


def word_count(text):
    # Count contractions as one written word and ignore Caramel pause tokens.
    return len(re.findall(r"\w+(?:['’]\w+)*", re.sub(r"<p:\d+>", " ", text)))


def target_wpm(pace, profile):
    if pace not in PACES:
        raise ValueError(f"Unknown pace. Choose from {', '.join(PACES)}.")
    if pace == "original":
        return None
    if pace == "natural":
        return profile.get("wpm", DEFAULT_WPM)
    return 145 if pace == "relaxed" else 210


def estimate(words, audio, rate):
    """Use the speech span including internal pauses, as in Voice evaluation."""
    if words < MIN_WORDS or not len(audio):
        return None
    try:
        start, end, _, _ = activity(audio, rate)
    except ValueError:
        return None
    return 60 * words * rate / (end - start)


def reference_wpm(text, audio, rate):
    words = word_count(text)
    if words < 8:
        return None
    wpm = estimate(words, audio, rate)
    if wpm is not None and 80 <= wpm <= 300:
        return round(wpm)
    return None


def file_wpm(text, path):
    """Measure the final recording without retaining its script."""
    words = word_count(text)
    if words < MIN_WORDS:
        return None
    audio, rate = sf.read(path, dtype="float32")
    wpm = estimate(words, audio, rate)
    return round(wpm) if wpm else None


def distance(wpm, target):
    """Treat proportional speedups and slowdowns equally."""
    return abs(math.log(wpm / target)) if wpm else math.inf

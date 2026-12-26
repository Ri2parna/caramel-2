"""Caramel-2's local web page."""

import argparse
import base64
import io
import json
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import soundfile as sf

import evaluation
import speech_pace
from caramel import FAST_STEPS, OUT_DIR, ROOT, VOICES, CaramelEngine
from caramel_audiovae import DEFAULT_CLONE_SECONDS, MAX_CLONE_SECONDS
from voice_clone import TranscriptMismatch, create_voice, delete_voice, preview_references, safe_name

MAX_REQUEST_BYTES = 1_000_000
MAX_CLONE_BODY = 64 * 1024**2
MAX_REFERENCE_BYTES = 200 * 1024**2
MAX_UPLOAD_BYTES = 45 * 1024**2
_META_LOCK = threading.Lock()

STUDIO = Path(__file__).resolve().parent / "studio"
COMPARISONS = {}


ASSETS = {
    "/": ("index.html", "text/html"),
    "/evaluate": ("index.html", "text/html"),
}


@lru_cache(maxsize=128)
def _peaks(path: Path, modified: int):
    """Cache waveform envelopes by file and modification time, without retaining audio."""
    with sf.SoundFile(path) as audio:
        width = max(1, (len(audio) + 767) // 768)
        peaks = []
        for block in audio.blocks(blocksize=width * 32, dtype="float32"):
            samples = np.abs(block)
            if samples.ndim > 1:
                samples = samples.max(axis=1)
            peaks.extend(np.maximum.reduceat(samples, np.arange(0, len(samples), width)).tolist())
        return json.dumps(peaks).encode("utf-8")


def _meta_path():
    return OUT_DIR / ".metadata.json"


def _load_metadata():
    path = _meta_path()
    if path.is_symlink() or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_metadata(entries):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = _meta_path()
    if path.is_symlink():
        return
    with _META_LOCK:
        data = _load_metadata()
        for name, meta in entries.items():
            if meta is None:
                data.pop(name, None)
            else:
                data[name] = meta
        # Prune entries for deleted WAVs so the index stays compact.
        data = {k: v for k, v in data.items() if (OUT_DIR / k).is_file() and not (OUT_DIR / k).is_symlink()}
        tmp = OUT_DIR / ".metadata.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


def _list_generations():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metadata = _load_metadata()
    items = []
    for p in OUT_DIR.glob("*.wav"):
        if p.is_symlink() or not p.is_file():
            continue
        try:
            info = sf.info(str(p))
            item = {"name": p.name, "duration": info.duration, "modified": p.stat().st_mtime}
            meta = metadata.get(p.name)
            if isinstance(meta, dict):
                item["meta"] = meta
            items.append(item)
        except Exception:
            continue
    return sorted(items, key=lambda item: item["modified"], reverse=True)


def _reference_path(value):
    """Resolve a recording path supplied by the local page, safely and predictably."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Choose a local recording to clone.")
    path = Path(value.strip()).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"Recording not found: {path}")
    if path.stat().st_size > MAX_REFERENCE_BYTES:
        raise ValueError("That recording is too large; use a clip under 200 MB.")
    return path


def _decode_reference_upload(audio_b64, filename):
    if not isinstance(audio_b64, str) or not audio_b64:
        raise ValueError("Choose a WAV or FLAC recording to clone.")
    suffix = Path(filename).suffix.lower() if isinstance(filename, str) and filename else ".wav"
    if suffix not in (".wav", ".flac"):
        raise ValueError("Choose a WAV or FLAC recording.")
    try:
        raw = base64.b64decode(audio_b64, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Could not read the uploaded recording.") from exc
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("That recording is too large; upload a clip under 45 MB.")
    return raw, suffix


def _delete_generation(name):
    if not isinstance(name, str) or not name or Path(name).name != name or not name.endswith(".wav"):
        raise ValueError("Invalid recording name.")
    path = OUT_DIR / name
    if path.is_symlink() or not path.is_file():
        raise ValueError("Recording not found.")
    path.unlink()
    try:
        _write_metadata({name: None})
    except OSError:
        pass


class _TrackedExecutor:
    """Single-worker executor so GET /api/voices can return a cached snapshot while busy."""
    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()
        self._active = 0

    @property
    def busy(self):
        with self._lock:
            return self._active > 0

    def submit(self, fn, *args, **kwargs):
        with self._lock:
            self._active += 1

        def run():
            try:
                return fn(*args, **kwargs)
            finally:
                with self._lock:
                    self._active -= 1

        try:
            return self._pool.submit(run)
        except Exception:
            with self._lock:
                self._active -= 1
            raise

    def shutdown(self, *args, **kwargs):
        return self._pool.shutdown(*args, **kwargs)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            # The browser can abandon waveform or audio requests on navigation.
            pass

    def _send(self, code: int, mime: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        if self.path in COMPARISONS:
            # Keep the standalone benchmark isolated from Studio's local APIs.
            self.send_header("Content-Security-Policy", "sandbox allow-scripts allow-downloads; "
                             "default-src 'none'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; media-src data:")
        self.end_headers()
        self.wfile.write(body)

    def _send_audio(self, path: Path):
        # Browsers use single byte ranges to probe WAV headers and seek.
        size = path.stat().st_size
        start, end = 0, size - 1
        match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", self.headers.get("Range", ""))
        partial = match and any(match.groups())
        if partial:
            first, last = match.groups()
            if first:
                start = int(first)
                if last:
                    end = min(end, int(last))
            else:
                start = max(0, size - int(last))
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

        remaining = end - start + 1
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(remaining))
        self.send_header("Cache-Control", "no-store")
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as audio:
            audio.seek(start)
            while remaining and (chunk := audio.read(min(remaining, 65536))):
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _voices(self, refresh=False):
        cache = getattr(self.server, "_voice_cache", None)
        if not refresh and cache is not None and getattr(self.server.model, "busy", False):
            return cache
        data = self.server.model.submit(self.server.engine.voice_catalog).result()
        self.server._voice_cache = data
        return data

    def _evaluation_get(self):
        port = self.server.server_port
        if (self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}")
                or self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none")):
            return self.send_error(403)
        try:
            parts = self.path.split("/")[3:]
            if not parts:
                data = evaluation.history()
            elif parts == ["progress"]:
                data = {"progress": evaluation.progress}
            elif len(parts) == 1:
                data = evaluation.report(parts[0])
            elif len(parts) == 2 and parts[1] == "blind":
                data = evaluation.blind(parts[0])
            elif len(parts) == 3 and parts[1] == "listen":
                return self._send_audio(evaluation.audio_path(parts[0], parts[2], listening=True))
            elif len(parts) == 2:
                return self._send_audio(evaluation.audio_path(*parts))
            else:
                return self.send_error(404)
        except (ValueError, OSError):
            return self._send(404, "application/json", b'{"error":"Evaluation unavailable."}')
        self._send(200, "application/json", json.dumps(data).encode())

    def do_GET(self):
        if self.path in ASSETS:
            filename, mime = ASSETS[self.path]
            self._send(200, mime + "; charset=utf-8", (STUDIO / filename).read_bytes())
        elif self.path.startswith("/api/evaluations"):
            self._evaluation_get()
        elif self.path == "/api/list":
            self._send(200, "application/json", json.dumps({"items": _list_generations()}).encode("utf-8"))
        elif self.path == "/api/voices":
            self._send(200, "application/json", json.dumps(self._voices()).encode("utf-8"))
        elif self.path.startswith(("/generations/", "/api/peaks/")):
            f = OUT_DIR / Path(unquote(self.path)).name
            if f.suffix != ".wav" or not f.is_file() or f.is_symlink():
                self.send_error(404)
            elif self.path.startswith("/api/peaks/"):
                try:
                    peaks = _peaks(f, f.stat().st_mtime_ns)
                except (OSError, sf.SoundFileError):
                    self.send_error(404)
                    return
                self._send(200, "application/json", peaks)
            else:
                self._send_audio(f)
        else:
            self.send_error(404)

    def _json_body(self):
        n = int(self.headers.get("Content-Length", 0))
        if self.path == "/api/evaluations":
            limit = evaluation.MAX_BODY
        elif self.path in ("/api/clone", "/api/reference-preview"):
            limit = MAX_CLONE_BODY
        else:
            limit = MAX_REQUEST_BYTES
        if not 0 < n <= limit:
            raise ValueError("The request is empty or too long.")
        req = json.loads(self.rfile.read(n))
        if not isinstance(req, dict):
            raise ValueError("Expected a JSON object.")
        return req

    def do_POST(self):
        if not self._from_local_page():
            self._send(403, "application/json", b'{"error":"Use the local page."}')
            return
        if self.path not in ("/api/generate", "/api/clone", "/api/reference-preview", "/api/delete-voice", "/api/delete-generation", "/api/evaluations", "/api/rate", "/api/delete-evaluation"):
            self._send(404, "application/json", b'{"error":"Not found"}')
            return
        try:
            req = self._json_body()
            if self.path == "/api/evaluations":
                result = evaluation.run(self.server, req)
            elif self.path == "/api/rate":
                result = evaluation.rate(req.get("id"), req.get("ratings"), req.get("preferences"),
                                         req.get("pair_preferences"))
            elif self.path == "/api/delete-evaluation":
                result = evaluation.delete(req.get("id"))
            elif self.path == "/api/delete-voice":
                self.server.model.submit(delete_voice, self.server.engine, req.get("name")).result()
                result = self._voices(refresh=True)
            elif self.path == "/api/delete-generation":
                _delete_generation(req.get("name"))
                result = {"deleted": req["name"]}
            elif self.path in ("/api/clone", "/api/reference-preview"):
                preview = self.path == "/api/reference-preview"
                name = None if preview else safe_name(req.get("name"))
                if req.get("backend", "caramel") not in ("caramel", "continuation") or req.get("fine_tune"):
                    raise ValueError("This voice engine or fine-tuning option is no longer supported.")
                try:
                    max_seconds = float(req.get("max_seconds", DEFAULT_CLONE_SECONDS))
                except (TypeError, ValueError, OverflowError):
                    raise ValueError("Use a number of seconds, between 1 and 60.")
                if not 1 <= max_seconds <= MAX_CLONE_SECONDS:
                    raise ValueError("Use between 1 and 60 seconds of reference audio.")
                extras = req.get("extra_references", [])
                if not isinstance(extras, list) or len(extras) > 3:
                    raise ValueError("Choose up to three additional recordings.")
                with tempfile.TemporaryDirectory() as tmp:
                    paths, total = [], 0
                    for index, item in enumerate([req, *extras]):
                        if not isinstance(item, dict):
                            raise ValueError("Invalid reference recording.")
                        if item.get("audio") is None:
                            paths.append(_reference_path(item.get("path")))
                            continue
                        raw, suffix = _decode_reference_upload(item["audio"], item.get("filename"))
                        total += len(raw)
                        if total > MAX_UPLOAD_BYTES:
                            raise ValueError("Upload at most 45 MB of recordings in total.")
                        path = Path(tmp) / f"reference{index}{suffix}"
                        path.write_bytes(raw)
                        paths.append(path)
                    if preview:
                        details, audio = preview_references(paths, max_seconds, req.get("transcript"),
                                                            req.get("selections"))
                        for item, wave in zip(details, audio):
                            buf = io.BytesIO()
                            sf.write(buf, wave, item["rate"], format="WAV", subtype="FLOAT")
                            item["audio"] = base64.b64encode(buf.getvalue()).decode("ascii")
                        return self._send(200, "application/json", json.dumps({"clips": details}).encode())
                    try:
                        self.server.model.submit(
                            create_voice, self.server.engine, paths[0], name, max_seconds=max_seconds,
                            transcript=req.get("transcript"), enable_match=req.get("enable_match") is True,
                            extra_references=paths[1:], review_transcript=req.get("review_transcript") is True,
                            selections=req.get("selections"),
                        ).result()
                    except TranscriptMismatch as exc:
                        return self._send(200, "application/json", json.dumps({"suggestion": str(exc)}).encode())
                result = {"voice": name, **self._voices(refresh=True)}
            else:
                text = str(req.get("text", "")).strip()
                voice = req.get("voice", VOICES[0])
                style = req.get("style", "normal")
                schedule = req.get("schedule", "cosine125_180")
                fast = req.get("fast") is True
                steps = FAST_STEPS if fast else int(req.get("steps", 16))
                seed = int(req.get("seed", 697))
                best_of = 1 if fast else max(1, min(4, int(req.get("best_of", 4))))
                pace = req.get("pace", "natural")
                match = not fast and req.get("match") is True
                options = dict(voice=voice, seed=seed, steps=steps, style=style, schedule=schedule, best_of=best_of,
                               match=match, pace=pace)
                lines = [line.strip() for line in text.splitlines() if line.strip()] if req.get("separate") is True else []
                meta_base = dict(voice=voice, style=style, pace=pace, seed=seed, steps=steps,
                                 best_of=best_of, fast=fast, match=match)
                if len(lines) > 1:
                    results = self.server.model.submit(self.server.engine.generate_many, lines, **options).result()
                    items = [{"name": path.name, "duration": seconds, "wpm": speech_pace.file_wpm(line, path)}
                             for line, (path, seconds, _) in zip(lines, results)]
                    _write_metadata({item["name"]: {**meta_base, "text": line[:240], "wpm": item["wpm"]}
                                     for line, item in zip(lines, items)})
                    result = {"items": items, "name": items[0]["name"], "elapsed": results[-1][2],
                              "duration": sum(item["duration"] for item in items)}
                else:
                    path, duration, elapsed = self.server.model.submit(
                        self.server.engine.generate, text, **options
                    ).result()
                    wpm = speech_pace.file_wpm(text, path)
                    _write_metadata({path.name: {**meta_base, "text": text[:240], "wpm": wpm}})
                    result = {"name": path.name, "duration": duration, "elapsed": elapsed, "wpm": wpm}
            self._send(200, "application/json", json.dumps(result).encode("utf-8"))
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr, flush=True)
            self._send(400, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))

    def _from_local_page(self):
        # Other websites must not be able to use the model.
        host = self.headers.get("Host")
        port = self.server.server_port
        return (host in (f"127.0.0.1:{port}", f"localhost:{port}")
                and self.headers.get("Origin") in (None, f"http://{host}")
                and self.headers.get_content_type() == "application/json")


def main():
    parser = argparse.ArgumentParser(description="Caramel-2 local web interface.")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        parser.error(f"can't use port {args.port} ({exc.strerror}). Try another one with --port.")

    print("Loading Caramel-2...", flush=True)
    t0 = time.perf_counter()
    # MLX arrays belong to the thread that made them, so one thread loads and runs the model.
    model = _TrackedExecutor()
    engine = model.submit(CaramelEngine).result()
    print(f"Ready in {time.perf_counter() - t0:.2f}s. Open http://127.0.0.1:{args.port}", flush=True)

    server.engine = engine
    server.model = model
    server._voice_cache = model.submit(engine.voice_catalog).result()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

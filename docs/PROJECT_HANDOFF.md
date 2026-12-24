# Caramel-2 project handoff

Updated 25 December 2026. This document records the work discussed and the state visible in the local project. The README contains setup instructions and command details. The earlier plan in [caramel-only-plan.md](caramel-only-plan.md) is a planning record and contains descriptions of the system before implementation.

## What this project does

Caramel-2 turns English text into speech locally on an Apple Silicon Mac. The project provides a command-line interface, a Python API and a local web app called Studio. It includes two built-in voices and supports creating a custom voice from a recording.

A voice profile stores processed information derived from the recording. The optional reference transcript is the exact text spoken in that recording. Caramel's speech model remains unchanged when a profile is created.

## Work completed

### Speed and generation

We investigated faster generation in both the default mode and fast draft mode. The project now has a faster draft using one take and seven steps, while the default uses 16 steps and selects from four takes. The engine can process independent lines together, reuse overlapping takes when the seed changes, and reuse the last render for an identical request. Metal optimizations are implemented in [caramel_metal.py](../caramel_metal.py).

The published timings in the README are original M3 Pro benchmarks. They should not be treated as fresh measurements of every change on this machine. Fast draft may sound less consistent because it uses fewer steps and one take.

### Creating voices from recordings

We built a recording-to-profile pipeline using the VoxCPM2 AudioVAE encoder and Caramel's model. The encoder turns the recording into audio features, which are used to create a local voice profile. The implementation is in [voice_clone.py](../voice_clone.py) and [caramel_audiovae.py](../caramel_audiovae.py).

Studio accepts a recording with or without a transcript. With no transcript, voice creation uses the selected length, 12 seconds by default and up to 60 seconds. With a transcript, it uses the complete 1–30 second clip and accepts up to 600 characters. Normal tone uses the transcript and audio together. The expressive tone options use the audio reference without the transcript.

Profiles are stored in `voices/` and should be treated as private. Only use a person's voice with permission. The local `voices/` directory was empty when checked on 24 December. A profile named `jess2` was reported as preserved after the earlier cleanup, but it is not currently present. The reason for that change has not been established.

### Voice match and evaluation

Voice match is optional. When enabled for a new profile, it stores a speaker vector from the reference. During generation it considers four takes, checks the words with Whisper, and uses ECAPA speaker similarity to break ties. This takes extra time. The feature is implemented in [voice_match.py](../voice_match.py).

The evaluation system compares generated speech with separate recordings of the same speaker. It reports speaker similarity, word errors, pitch, pace and pauses, and supports anonymous listening ratings. The optional evaluation environment and model setup are described in the README. Evaluation data is stored locally in `evaluations/`. Its history was empty when checked on 24 December.

Speaker similarity is an automatic comparison, not a percentage of voice accuracy. Recognition and pitch estimates can be wrong. Listening to separate test sentences remains important for judging resemblance, emotion and naturalness.

### Qwen experiment and retirement

We previously added Qwen3-TTS as a second cloning engine and compared it with Caramel. The user preferred the lifelike expression heard in Caramel samples. After reviewing the experiments, the agreed direction was to retain Caramel as the sole speech engine.

Qwen's model, tokenizer, dedicated environment and files were archived outside the project at `/Users/rituparna/Projects/caramel-2-qwen-archive/`. The archive includes checksums and restoration notes. The moved environment may need to return to its original location or be rebuilt. The active project no longer depends on Qwen.

The `jess` Qwen profile, the saved `take 1` reference recording and previous evaluation runs were deleted at the user's request. Existing Studio generations were preserved and passed checksum verification during the cleanup.

### Fine-tuning experiments

We tried per-voice adjustments and two small shared adapters while keeping the main Caramel weights frozen. On a small expressive evaluation, neither shared adapter consistently improved over transcript-assisted Caramel. The user chose to remove experimental fine-tuning from the project, including its code, learned adjustments and training data. Transcript-assisted cloning remains available and does not train the model.

For historical context, an automated test of 24 expressive lines from four actors reported mean speaker similarity of 0.468 for transcript-assisted Caramel and 0.459 for Qwen. Caramel selected from four takes and Qwen used one. Those figures are cosine similarity scores, not accuracy percentages. The set was small and is no longer retained locally, so it cannot establish that the models are equally accurate or that emotional quality is preserved.

### Studio experience

All frontend assets under `studio/` were consolidated into a single [studio/index.html](../studio/index.html), which [web.py](../web.py) serves for both `/` (Speech Studio) and `/evaluate` (Voice evaluation). The page switches views by pathname with scoped CSS and isolated scripts.

Studio includes:
- An **Add a voice** dialog with WAV/FLAC drag-and-drop and file picking (up to 45 MB, uploaded via `/api/clone` into a temporary file cleaned up immediately) alongside an optional local Mac path fallback, transcript input, and Voice match toggle.
- Generation history with a `.metadata.json` sidecar storing tone, mode (`Draft`/`Matched`), `wpm`, `seed`, and script snippet per WAV (leaving WAV files untouched), plus deletion via a shared in-page confirmation dialog.
- Speaking pace selection (`natural`, `relaxed`, `brisk`, `original`) backed by [speech_pace.py](../speech_pace.py).
- Shared light/dark theme toggle (respecting `prefers-color-scheme: dark` on both `/` and `/evaluate`), safe early waveform seeking, draft and settings persistence in `localStorage` (`caramel-draft`), elapsed timers for long runs, reduced-motion handling, and floating toast feedback.
- On `/evaluate`, shared canvas waveform players (decoded locally with `AudioContext.decodeAudioData`), a blind-listening progress bar, keyboard shortcuts (`Space` play/pause clip, `R` play/pause reference, `1`–`5` rate), and in-page confirmation dialogs instead of browser `confirm()`.

## Running the project

From the project directory, start Studio with

```bash
.venv/bin/python web.py
```

Open `http://127.0.0.1:7860`. The README covers initial setup, model downloads, voice creation, evaluation and command-line usage.

## Verification and limitations

On 25 December 2026, the automated suite passed 46 tests (`.venv/bin/python -m unittest -q`), `node --check` passed on the inline scripts in `studio/index.html`, CSS/ID checks and `git diff --check` passed, and upload/metadata smoke tests passed against `web.py`. The user verified the live browser pass. Earlier, during the Caramel-only migration on 24 December, both voice creation paths, normal and expressive generation, Voice match, and a complete evaluation for each path were exercised.

The original before-and-after baseline audio was accidentally overwritten during migration testing. Therefore there is no retained direct listening comparison proving that expressive quality stayed unchanged. Evaluation dependencies are installed (`evaluation.ready()` is `True`), so a new evaluation can be run at `/evaluate` once a fresh reference recording and separate test recordings are available.

Model weights, environments, voice profiles, generated recordings and evaluation data are local assets and are not included in Git.

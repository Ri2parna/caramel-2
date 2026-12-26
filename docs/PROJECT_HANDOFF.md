# Caramel-2 project handoff

Updated 26 December 2026. Caramel is the sole generation engine. Studio can create, preview and evaluate a voice locally. Phases 1 and 2 are part of the app. Phases 3 and 4 were completed as experiments, with their findings and listening reports retained. The evidence has yet to justify model adaptation. See the [README](../README.md) for setup and usage.

## What this project does

Caramel-2 turns English text into speech locally on an Apple Silicon Mac. The project provides a command-line interface, a Python API and a local web app called Studio. It includes two built-in voices and supports creating a custom voice from a recording.

A voice profile stores processed information derived from the recording. The optional reference transcript is the exact text spoken in that recording. Caramel's speech model remains unchanged when a profile is created.

## Work completed

### Speed and generation

We investigated faster generation in both the default mode and fast draft mode. The project now has a faster draft using one take and seven steps, while the default uses 16 steps and selects from four takes. The engine can process independent lines together, reuse overlapping takes when the seed changes, and reuse the last render for an identical request. Metal optimizations are implemented in [caramel_metal.py](../caramel_metal.py).

The published timings in the README are original M3 Pro benchmarks. They should not be treated as fresh measurements of every change on this machine. Fast draft may sound less consistent because it uses fewer steps and one take.

### Creating voices from recordings

We built a recording-to-profile pipeline using the VoxCPM2 AudioVAE encoder and Caramel's model. The encoder turns the recording into audio features, which are used to create a local voice profile. The implementation is in [voice_clone.py](../voice_clone.py) and [caramel_audiovae.py](../caramel_audiovae.py).

Studio accepts a recording with or without a transcript. With no transcript, voice creation uses the selected length, 12 seconds by default and up to 60 seconds. With a transcript, it uses the complete 1–30 second clip and accepts up to 600 characters. Normal tone uses the transcript and audio together. The expressive tone options use the audio reference without the transcript. New profiles shorten long quiet edges and can combine a main clip with up to three additional clips of the same speaker. Only the main clip supplies the continuation. Studio offers local English transcript review when the evaluation setup is available.

Profiles are stored in `voices/` and should be treated as private. Only use a person's voice with permission. After the earlier cleanup, the app rebuilt a short-reference `jess-enhanced` profile and later added `jess-conversation` from three clips. The latter stores a reference pace of 196 WPM. Both support transcribed Normal tone and Voice match. The original `jess` profile is absent from the active voice library. The saved evaluation still contains its recordings.

#### Add one voice file

Run the existing encoder once with a WAV or FLAC recording. This writes one self-contained voice file. A compatible Caramel installation can use it by copying it into `voices/` with its original filename. Normal playback uses the compatible Caramel model weights and the profile. The source recording and encoder are used during voice creation. Voice match additionally needs the optional evaluation setup on the destination.

```bash
.venv/bin/python voice_clone.py /path/to/recording.wav --name my-voice
.venv/bin/python caramel.py --voice my-voice "Hello there."
```

The profile contains five required tensors. `bk`, `bv`, `rk` and `rv` hold the cached audio context from Caramel's language models. `vec` helps rank takes for voice resemblance. Optional fields store the continuation audio and its exact transcript, reference lengths, observed WPM and Voice match measurements. Keep the filename stem aligned with the tensor names. See [profile validation](../caramel.py) and the [one-time encoder](../voice_clone.py).

### Voice match and evaluation

Voice match is optional. When enabled for a new profile, it stores a speaker vector and delivery measurements. During generation it checks four takes with Whisper and compares ECAPA speaker similarity. Among close matches it considers pitch, tone color and timing. Expressive tones allow wider pitch movements and dramatic pauses. The winning audio is never pitch-shifted or time-stretched for matching. This takes extra time. The feature is implemented in [voice_match.py](../voice_match.py).

Voice match and evaluation share the [model setup and measurement code](../evaluation_models.py). Only the explicit `--download` command fetches model files. Studio runs `--measure` in the separate evaluation environment so the speech engine can run without loading Torch or Whisper.

The evaluation system compares generated speech with separate recordings of the same speaker. It reports speaker similarity, word errors, pitch, pace and pauses, and supports anonymous listening ratings. The optional evaluation environment and model setup are described in the README. Evaluation reports and listening audio stay under `evaluations/` on this Mac.

ECAPA speaker similarity measures the cosine between voice embeddings. Whisper reports possible word edits. Both are useful for spotting disagreement, and both participate in selection. Listening to separate test sentences remains important for judging resemblance, emotion and naturalness.

## Voice cloning phases

### Phase 1 — Compare all four takes

In **Voice evaluation**, choose **Compare all four takes**. Compare one or two saved profiles, or build a temporary profile from one to four recordings. Upload a reference to play during the test. Separate real readings and a different-speaker control are optional. Each seed group generates four takes using 16 steps. The report preserves the seeds, profile fingerprints, settings, native audio, both selectors' choices when available, and level-matched listening audio.

Default ranks unmastered takes using acoustic quality, latent speaker resemblance, duration and stop status. Voice match checks the words and speaker similarity of mastered takes and can use delivery and pace to break close ties. The diagnostic runs both selectors on the same decoded batch. The blind view hides labels and scores, allows favorites, ties or “none,” asks for separate resemblance, naturalness and delivery ratings, and supports a direct pair comparison when two profiles are tested. The [evaluator](../evaluation.py) and [Studio](../studio/index.html) remain part of the app.

The saved Jess pilot used three scripts, Normal, Excited and Serious tones, and seeds 697–700. The original and enhanced profiles produced 24 takes. In one listener session, the enhanced profile's takes averaged half a point higher on each of the three 1–5 scales. On the selected profile pairs, Normal tied, Excited favored enhanced, and Serious favored original. Both Default and Voice match found one of the listener's three favorites for the enhanced profile, on different lines. In Normal, take 698 scored 5/5 for resemblance and had zero recognized word edits. Its ECAPA score was about 0.054 below take 697, outside Voice match's 0.045 window. The best Excited and Serious takes rated 3/5 for resemblance, so changing the selector alone had limited room to help on those lines.

### Phase 2 — Preview and prepare the reference

**Add a voice → Preview reference** shows the proposed excerpt, timing, detected speech, recognized words when available, and warnings for clipping, duplicate clips or possible speaker differences. The user can play it, edit both edges, preview again and apply the exact excerpt. The trim keeps a contiguous span, preserving pauses inside it. The optional speech detector can suggest an ending near a natural pause. Studio restores the edges of a proposed trim when the recognized words change, and the user can restore the available original boundaries manually. Previewed samples matched the samples passed to the encoder. CLI users can use `--preview` and `--excerpt START END`.

The 3.715-second Jess recording contained 2.46 seconds of audible speech and six words. It was too short to estimate the speaker's typical pace or pauses. A tight speech-detection cut lost the opening word, while the current edge trim and a more conservative detector setting preserved the full script. In a separate fixed-seed check on the drawing line, the combined trim and transcript correction reduced detected word errors from one to zero. The ECAPA score fell from 0.449 to 0.379 and internal quiet time went from 3.72 to 1.86 seconds. The test supports reviewing cuts and studying delivery as well as word accuracy. It does not establish a universal trimming threshold.

For a new comparison, use a clean conversational recording as the main clip and add distinct deliveries from the same speaker if they are available. Keep the main transcript aligned to the exact selected audio. Save separate recordings of the same speaker reading the test sentences for evaluation. The one-clip workflow remains supported.

### Phase 3 — Compare generation methods

The experiments kept the same Caramel weights and production presets. Baseline checks reproduced the saved winners for both Jess profiles across Normal, Excited and Serious, within PCM-24 rounding. Direct generation for the enhanced profile also matched the saved audio.

| Experiment | Result |
| --- | --- |
| Audio-only and exact continuation | The Normal test held the enrolled voice, script and seeds fixed while toggling the prompt and transcript. With Voice match, both winners had zero detected edits. Exact continuation scored 0.379 for speaker similarity and audio-only scored 0.335. The Excited and Serious outputs were identical between conditions because those tones use the audio reference and tone instruction. The tone-matched recording comparison still needs contrasting recordings of the same speaker. |
| Continuous and sentence-by-sentence | Splitting the Normal paragraph raised whole-clip similarity from 0.379 to 0.519. Internal quiet time rose from 1.86 s to 3.90 s, Whisper flagged one word and the brief “Oh, wow” chunk had weak agreement with the rest. Splitting also improved the whole-clip score in the Excited test. Listen to the joins and the voice across the entire passage before judging the result. |
| Before and after mastering | Four pairs shared the same decoded waveform and sample count. Their listening copies were matched at −20 LUFS using constant gain. Mastering changed the spectral balance and left detected word errors unchanged. The saved pairs let a listener judge breath, consonants and vocal texture. |

### Phase 4 — Compare take selection rules

- Replaying the same batches reproduced six Default winners and three Voice match winners. The three original Jess batches used saved scores and mastered audio as a proxy because the original profile was no longer available to regenerate. Removing the latent speaker term from Default gained one pilot favorite. Removing harmonic clarity or the pause-noise term lost one. No individual Voice match rule removal changed a winning take. Seven recognition differences were flagged for review, including two on the listener's favorites.
- The experimental reranker considered phrase pitch and energy, mid-phrase pauses, roughness, breaths and speaker drift. It tested a bounded adjustment after the word and speaker checks. All three Voice match winners stayed the same. Normal and Excited each left one eligible take, and the two eligible Serious takes offered too little dependable continuity evidence to change the result.
- The retry test allowed one extra four-take batch at the same quality, using seeds 701–704 after 697–700. The three ordinary lines never triggered a retry. One difficult line triggered because Whisper found a possible word error in every candidate. The retry added 9.14 seconds and the first winner was kept because it had fewer detected word errors. A repeat should measure the extra time and whether the retry is preferred by ear.

### Saved listening reports

Start Studio and open **Voice evaluation**. These local report links also work when Studio runs on port 7861. Each saved evaluation retains audio and any submitted ratings. The Phase 3 and 4 comparisons had no ratings at the time of consolidation.

| Saved run | Blind listening |
| --- | --- |
| Jess original and enhanced, all 24 takes | [Original Jess pilot](http://127.0.0.1:7861/evaluate#listen/e8deaa4c9a3d8d85243299b99070959c) |
| Phase 3 conditioning | [Audio-only and exact transcript](http://127.0.0.1:7861/evaluate#listen/544dc057682112ecab7add609577ad10) |
| Phase 3 long passage | [Continuous and split](http://127.0.0.1:7861/evaluate#listen/007a1a072f27d51cbed281bd57c34002) |
| Phase 3 mastering | [Before and after mastering](http://127.0.0.1:7861/evaluate#listen/0ee02d4835d668d62f1a720b8bddcb06) |
| Phase 4 reranking | [Baseline and experimental choices](http://127.0.0.1:7861/evaluate#listen/9b9c7969d49a7acba6846415decc2b7d) |

### Research that informed the work

- Separate identity conditioning from transcript-backed continuation. Caramel uses VoxCPM2's two modes. Qwen3-TTS and Chatterbox provide comparable design ideas for reference roles. [VoxCPM2](https://github.com/OpenBMB/VoxCPM#-ultimate-cloning) · [Qwen3-TTS prompt creation](https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/inference/qwen3_tts_model.py) · [Chatterbox conditioning](https://github.com/resemble-ai/chatterbox/blob/master/src/chatterbox/tts.py)
- Use natural pause boundaries and speech detection as suggestions. Keep an audible margin and check the words in the actual cut. Coqui XTTS also informed the distinction between averaging speaker measurements and combining reference audio. [F5-TTS preparation](https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/infer/utils_infer.py) · [OpenVoice segmentation](https://github.com/myshell-ai/OpenVoice/blob/main/openvoice/se_extractor.py) · [Coqui XTTS](https://github.com/coqui-ai/TTS/blob/dev/TTS/tts/models/xtts.py)
- Separate intelligibility, speaker similarity and listener judgment. Keep test audio out of selection. WavLM could provide an additional evaluation score if the dataset grows. [Seed-TTS evaluation](https://github.com/BytedanceSpeech/seed-tts-eval) · [Open TTS Leaderboard](https://github.com/huggingface/open-tts-leaderboard) · [AudioLabs webMUSHRA](https://github.com/audiolabs/webMUSHRA)

### Decision on Phase 5

The pilot supports retaining the current engine and selectors. There is one rated Jess session and no separate real readings of its test lines. No training or model adaptation was promoted. A larger evaluation should compare fresh scripts across speakers and tones, include listeners familiar with the voices, and report intelligibility, naturalness, delivery, resemblance and generation time separately. If even the listener's favorite takes still miss the voice with varied, clean references, consider a reversible adaptation experiment.

### Cleanup

The retired phase plans, CLI runners, dedicated experiment tests, raw outputs and working logs went to the Mac's Trash after their design and findings were consolidated here. The Studio reports, their audio and ratings, the profile files, normal generation history and model weights were retained. Re-running the standalone experiments requires restoring their runners.

### Qwen experiment and retirement

We previously added Qwen3-TTS as a second cloning engine and compared it with Caramel. The user preferred the lifelike expression heard in Caramel samples. After reviewing the experiments, the agreed direction was to retain Caramel as the sole speech engine.

Qwen's model, tokenizer, dedicated environment and files were archived outside the project at `/Users/rituparna/Projects/caramel-2-qwen-archive/`. The archive includes checksums and restoration notes. The moved environment may need to return to its original location or be rebuilt. The active project no longer depends on Qwen.

The `jess` Qwen profile, the saved `take 1` reference recording and previous evaluation runs were deleted at the user's request. Existing Studio generations were preserved and passed checksum verification during the cleanup.

### Fine-tuning experiments

We tried per-voice adjustments and two small shared adapters while keeping the main Caramel weights frozen. On a small expressive evaluation, neither shared adapter consistently improved over transcript-assisted Caramel. The user chose to remove experimental fine-tuning from the project, including its code, learned adjustments and training data. Transcript-assisted cloning remains available and does not train the model.

For historical context, an automated test of 24 expressive lines from four actors reported mean speaker similarity of 0.468 for transcript-assisted Caramel and 0.459 for Qwen. Caramel selected from four takes and Qwen used one. Those figures are cosine similarity scores, not accuracy percentages. The set was small and is no longer retained locally, so it cannot establish that the models are equally accurate or that emotional quality is preserved.

### Studio experience

All frontend assets under `studio/` were consolidated into a single [studio/index.html](../studio/index.html), which [web.py](../web.py) serves for both `/` (Speech Studio) and `/evaluate` (Voice evaluation). The page switches views by pathname with scoped CSS and isolated scripts.

Studio includes the following features.

- An **Add a voice** dialog with WAV/FLAC drag-and-drop and file picking (up to 45 MB, uploaded via `/api/clone` into a temporary file cleaned up immediately) alongside an optional local Mac path fallback, transcript input, and Voice match toggle.
- Generation history with a `.metadata.json` sidecar storing tone, mode (`Draft`/`Matched`), `wpm`, `seed`, and script snippet per WAV (leaving WAV files untouched), plus deletion via a shared in-page confirmation dialog.
- Speaking pace selection (`natural`, `relaxed`, `brisk`, `original`) backed by [speech_pace.py](../speech_pace.py).
- Shared light/dark theme toggle (respecting `prefers-color-scheme: dark` on both `/` and `/evaluate`), safe early waveform seeking, draft and settings persistence in `localStorage` (`caramel-draft`), elapsed timers for long runs, reduced-motion handling, and floating toast feedback.
- On `/evaluate`, shared canvas waveform players (decoded locally with `AudioContext.decodeAudioData`), a blind-listening progress bar, keyboard shortcuts (`Space` play/pause clip, `R` play/pause reference, `1`–`5` rate), and in-page confirmation dialogs instead of browser `confirm()`.

## Original migration plan

The following summarizes the agreed scope and safeguards for retiring Qwen. The preceding sections record what happened, including the later absence of `jess2` and the baseline limitation below.

1. **Inventory the project while Studio is idle.** Record checksums for the original model weights, `jess2` and saved generations. Capture fixed-script, fixed-seed examples of both cloning methods outside Studio history. Preserve local code edits.
2. **Archive Qwen before cleanup.** Preserve relative paths for the weights, speech tokenizer, environment, requirements, dedicated source and tests. Save the integration changes from shared files separately. Include original paths, checksums and restoration instructions. Exclude recordings and profiles. Avoid overwriting any previous archive and restore moved files if verification fails.
3. **Use one voice creation flow.** Apply the same transcript rules in Studio, the API, the CLI and temporary evaluation voices. Treat whitespace as an empty transcript. For transcribed recordings, hide the length control and reject an over-limit clip before saving. Keep both cloning paths available pending a later decision. Retire Qwen and fine-tuning controls, training scripts and old comparison routes. Explicit requests for retired features should give a clear error.
4. **Verify both paths.** Save and reload temporary profiles, including a complete transcribed reference longer than 12 seconds. Check blank inputs and invalid lengths. Compare wording, timing, speaker resemblance and expression across normal and expressive tones, both built-in voices, `jess2` and Voice match. Run fresh evaluations for both methods, check playback and transcript handling, and retain regression coverage.
5. **Limit cleanup to approved data.** The agreed scope included `jess`, the 28-second `take 1` reference, previous evaluation runs, scores, votes, reports, test clips and fine-tuning artifacts. The plan protected `jess2`, Studio generations, original Caramel weights and recordings outside the project. Final checks covered the archive, protected files, empty evaluation history and absence of retired controls.

## Running the project

From the project directory, start Studio with

```bash
.venv/bin/python web.py
```

Open `http://127.0.0.1:7860`. The README covers initial setup, model downloads, voice creation, evaluation and command-line usage.

## Verification and limitations

On 26 December 2026, all 41 retained tests passed after cleanup. Checksums matched for retained profiles, saved evaluations and generation history. Both custom voices appeared in Studio, and audio streamed for all five saved evaluations.

On 25 December 2026, we consolidated 46 Python tests into 38. All 38 passed with `.venv/bin/python -m unittest -q`. Coverage.py recorded the same 1,050 statements and 244 branches across nine application modules before and after consolidation.

Earlier that day, `node --check` passed on the inline scripts in `studio/index.html`, CSS/ID checks and `git diff --check` passed, and upload/metadata smoke tests passed against `web.py`. The user verified the live browser pass. Earlier, during the Caramel-only migration on 24 December, both voice creation paths, normal and expressive generation, Voice match, and a complete evaluation for each path were exercised.

The original before-and-after baseline audio was accidentally overwritten during migration testing. Therefore there is no retained direct listening comparison proving that expressive quality stayed unchanged. Evaluation dependencies are installed (`evaluation.ready()` is `True`), so a new evaluation can be run at `/evaluate` once a fresh reference recording and separate test recordings are available.

Model weights, environments, voice profiles, generated recordings and evaluation data are local assets and are not included in Git.

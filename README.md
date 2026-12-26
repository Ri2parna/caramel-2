# Caramel-2, a voice model that runs on your MacBook

![Caramel-2](cover.png)

**Caramel-2 is a 1.1B parameter text-to-speech model that we believe is the current state-of-the-art at producing human-sounding audio.** It's free, open source and runs on consumer-grade hardware.

You type a sentence and it says it like a person would. It can laugh, hesitate and stutter the way humans do. Caramel includes two English voices and runs offline on a Mac with Apple Silicon after setup. In [Studio](#use-it-in-your-browser), you can [add a voice from a recording](#add-a-voice-from-a-recording), [compare all four takes](#voice-evaluation) and [listen to experimental results](#voice-cloning-results).

It was built entirely on [Cloudy](https://cloudy.so).

- [Listen to it](https://cloudy.so/caramel), the post has 16 clips
- [Download the model](https://huggingface.co/naklecha/caramel-2) from Hugging Face
- It's free to use, including commercially

Project history and decisions are in the [project handoff](docs/PROJECT_HANDOFF.md).

## set it up

The easy way is to let your coding agent do it. Copy this prompt into Claude Code, Codex or Cursor. It asks what you want to make first, then sets everything up. If you don't have a Mac, it can try to get Caramel-2 running on what you do have, like an NVIDIA GPU. We've only tested it on Macs.

```text
Help me set up Caramel-2 and make something magical with it. Caramel-2 is a free, open source text-to-speech model that sounds like a real person talking. You handle the setup, I'll bring the ideas.

What it can do:
- Two English voices in one model, caramel-2-female and caramel-2-male, so two people can talk to each other. More voices can be added from a clean recording; the commands are in README.md. Only clone voices we have the right to use.
- Six tones: normal, thinking, happy, excited, serious and shout.
- Pauses. Write <p:200>, <p:500> or <p:900> in the text for a short, medium or long one. They are hints, so the exact length varies.
- Hesitations and stutters. Type them the way people say them, like "um," or "I... I think so".
- Laughs and breaths. They come from the model when the line calls for them. There is no tag for them.
- A different take of the same line with another --seed. By default it makes four takes and weighs clarity, voice similarity and speaking pace. --best-of 1 makes one, about twice as fast.
- Streaming from Python, so audio starts playing while the rest is still being made. On an M3 Pro the first sound takes about 0.2 seconds.
- A local web page where I can type text, pick a voice and a tone, and hear it. Start it with .venv/bin/python web.py.
- It saves 48 kHz WAV files, and everything runs offline.

1. Look at my computer before you install anything. Caramel-2 is built for MacBooks and other Macs with Apple Silicon, and needs about 4 GB of free disk space.

2. Then talk to me, in one short message:
   - Tell me in a few friendly sentences what Caramel-2 can do, and that we can build something magical with it.
   - Give me three or four ideas. If you already know what I'm working on, fit them to that. Some starting points: a bedtime story with my kid's name in it, a phone call between two old friends, a tiny podcast about something I love, a voice for my app or game.
   - Ask me what topic I want to hear first, and whether I have something bigger in mind.
   - If this isn't a Mac with Apple Silicon, say so kindly. Explain that Caramel-2 is built for MacBooks and can be ported to other hardware, such as an NVIDIA GPU, and ask if I'd like you to do that.
   Wait for my answer. If I have no topic, pick a fun one yourself.

3. Set it up. On a Mac, check for git, uv and ffmpeg, and install any that are missing with Homebrew. Then run:
   git clone https://github.com/naklecha/caramel-2.git
   cd caramel-2
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python -r requirements.txt
   .venv/bin/python -m huggingface_hub.cli.hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
   The model is about 2.4 GB. Read README.md while it downloads.

   If I said yes to a port, get the code and the model the same way, but leave mlx out of the install. On Linux with an NVIDIA GPU, first try MLX's own CUDA build, mlx[cuda] at the version in requirements.txt. caramel.py may run on it with few changes. If that doesn't work, or on other hardware, rewrite the MLX parts in PyTorch. The whole model is in caramel.py and the weights are ordinary safetensors files. Nobody has tested Caramel-2 off a Mac yet, so tell me how it goes, and check that the speech is clear and says the right words before you call it done.

4. Make the first recording about my topic. Write a short script the way people really talk, with a hesitation, a pause or a change of tone where it fits, and use both voices if it suits the topic. Make each line its own file, one to three sentences long, since long text causes more mistakes. Write numbers out as words. For example:
   .venv/bin/python caramel.py --tone happy -o 01.wav "Wait, hold on... you actually got the apartment?"
   .venv/bin/python caramel.py --voice caramel-2-male -o 02.wav "I did. <p:500> I, um... I still can't believe it."
   Files are saved in generations/. Join the lines with ffmpeg and play the result for me, with afplay on a Mac. If a line sounds off, try another seed.

5. Ask me what I think and what we should make next, then help me build it. For anything with many lines, use CaramelEngine from Python so the model loads only once. Tell me where everything is installed and how to make it say anything I want.

If something fails, fix it and try again, or tell me exactly what is blocking you. Don't ask me to paste passwords, keys or tokens into this chat.
```

### or do it by hand

You need a Mac with Apple Silicon, about 4 GB of free disk space, and `uv` and `ffmpeg` (`brew install uv ffmpeg`).

```bash
git clone https://github.com/naklecha/caramel-2.git
cd caramel-2
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# download the model, about 2.4 GB
.venv/bin/python -m huggingface_hub.cli.hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
```

## make it talk

```bash
.venv/bin/python caramel.py "Hey, um... I'm Caramel. This is actually my voice."
```

That saves a WAV file in `generations/`. Here's the male voice, and a tone:

```bash
.venv/bin/python caramel.py --voice caramel-2-male "Wait, hold on... you actually got the apartment?"
.venv/bin/python caramel.py --tone happy "I can't believe you remembered."
```

## what you can change

| | what to write |
| --- | --- |
| voice | `--voice caramel-2-female` (default), `--voice caramel-2-male`, or a cloned name from `voices/` |
| tone | `--tone normal`, `thinking`, `happy`, `excited`, `serious` or `shout` |
| speaking pace | `--pace natural` (default), `relaxed`, `brisk` or `original` |
| hesitations | just type them, like `um,` or `I... I think so` |
| pauses | `<p:200>`, `<p:500>` or `<p:900>` in the text, for a short, medium or long pause |
| a different take | `--seed 42`, or any other number |
| fast draft | `--fast` makes one take with 7 steps, the same settings used for streaming |
| speed | `--best-of 1` makes one take instead of four |
| file name | `-o hello.wav` |

The pauses are hints, not timers. We measured 145 takes and only 23 landed within 0.1 seconds of the number we asked for, so if the length matters, try a few seeds.

## Speaking pace

In Studio, choose **Speaking pace** below Tone. In Python, pass `pace="relaxed"` to `generate` or `generate_many`. For example, to try the slower setting from the command line, run

```bash
.venv/bin/python caramel.py --pace relaxed "Wait, you kept that little drawing I made you? You even framed it!"
```

- **Natural** prefers the reference speaker’s measured pace when available. Otherwise it aims for 175 words per minute.
- **Relaxed** aims for 145. With Normal tone and no transcribed continuation, it also asks the model to speak slowly with natural pauses.
- **Brisk** aims for 210.
- **Original** restores the previous take selection with no target rate.

These are preferences. Caramel chooses among intact takes with similar clarity and voice scores. It keeps the requested tone and never stretches the finished audio. Different settings can pick the same take. Try a different seed if the result still feels rushed. Fast draft, single takes, streaming and lines under five words skip pace selection.

Studio and the CLI estimate words per minute from the written script and the time from first to last audible speech. Internal pauses count. Pause markers do not count as words. Estimates can be off for numbers, abbreviations or missed words. Studio shows the range for a batch, excluding lines under five words.

New voice profiles can store a reference pace when the sample has at least eight words and measures between 80 and 300 words per minute. An exact transcript gives the word count directly. Without one, Caramel can count words locally using the optional Voice evaluation installation. It discards the automatic transcript. Older profiles and samples without a reliable estimate use the Natural fallback.

## add a voice from a recording

You can add a voice from a clean recording without retraining the model. Use a single speaker, little background noise and at least a few seconds of speech. **Only clone voices you have the right to use.**

The waveform encoder isn't part of the original download. Fetch it once, about 360 MB, then build a profile:

```bash
.venv/bin/python -m huggingface_hub.cli.hf download hahihula/VoxCPM2-audiovae-safetensors audiovae.safetensors --local-dir weights
.venv/bin/python voice_clone.py ~/Desktop/my-recording.wav --name my-voice
.venv/bin/python caramel.py --voice my-voice "Hello there."
```

Use a mono or stereo WAV or FLAC file with at least one second of audio. Caramel reads the first 12 seconds by default. Set `--max-seconds` between 1 and 60 to change that. Caramel shortens long quiet edges within the selected audio, leaving a margin around speech. It keeps internal pauses. Cut out music, other speakers and long introductions first. Quiet detection cannot identify speakers.

For a voice with more variety, use **Additional recordings** in Studio or repeat `--extra-reference` on the command line. Choose up to three more clips of the same speaker, ideally different sentences recorded under similar conditions. Caramel uses the first 12 seconds of each additional clip, with a 60-second total across all selected clips. Studio accepts up to 45 MB of uploads combined.

```bash
.venv/bin/python voice_clone.py main.wav --name my-voice-2 --extra-reference story.wav --extra-reference question.wav
```

Caramel saves the profile locally in `voices/my-voice.safetensors`. Treat this file as private because it can reproduce the voice. Use a new name for each profile. Names can contain up to 48 letters, digits, dots, dashes and underscores and must start with a letter or digit. Run `.venv/bin/python voice_clone.py --list` to see usable voices or add `--dry-run` to the cloning command to check a recording without saving it.

In the web app, press **Add a voice**. Drop or browse a local WAV or FLAC file (up to 45 MB), or expand **Or enter a path on this Mac** to use a file path directly. Relative paths start at the project directory. Studio selects the new voice automatically. If you create one in the terminal, refresh the page to update the voice picker and history filter.

Choose **Preview reference** to hear the exact excerpt before saving. Adjust the start and end, preview again, then choose **Use these excerpts**. **Preview without edge trims** restores the available audio within the duration limit. The optional evaluator checks whether the proposed cut changes the recognized words and can suggest an ending near a natural pause. Clipping, duplicate recordings and possible differences between speakers are shown as review cues. When a main excerpt has a transcript, use the exact words in that excerpt.

In the terminal, `voice_clone.py recording.wav --preview` shows the suggested boundaries in samples at the stated sample rate. Use `--excerpt START END` with times in seconds to select the main clip for a preview or a clone.

## Reference transcripts

Optionally enter the exact words spoken in the complete reference recording. The clip must be 1–30 seconds and the transcript can contain up to 600 characters. Transcribe only the main clip. Normal tone continues that clip with its transcript. Expressive tones use audio alone so the requested performance can vary. All clips contribute to the voice.

With the optional evaluation setup, Studio checks English words locally before saving. If recognition disagrees, edit the transcript, use the suggestion, or choose **Keep my words**. Check punctuation yourself. Recognition can miss names and expressive speech. The CLI warns and keeps your wording. Leaving the transcript blank always creates an audio-only voice.

```bash
.venv/bin/python voice_clone.py ~/Desktop/rain.wav --name rain-prompt --transcript "I love the sound of rain in the morning."
```

## Voice match

After installing the voice evaluation dependencies and models below, reload Studio. Studio checks **Enable voice matching** by default when available. It stores a speaker vector plus pitch, pause and frequency measurements from your recordings in the local profile. Selecting a new matching voice turns on **Voice match**. You can switch it off for faster generation. The CLI requires `--enable-match` when cloning and `--match` when generating. Treat it as private. Older Caramel profiles still work with normal generation. To use matching with one of those voices, add its original recording under a new name with matching enabled.

```bash
.venv/bin/python voice_clone.py ~/Desktop/rain.wav --name rain-caramel --enable-match
.venv/bin/python caramel.py --voice rain-caramel --match "Did you want to go for a walk today?"
```

In Python, pass `match=True` to `generate` or `generate_many`. Matching uses four consecutive seeds per line. It skips unfinished Caramel takes, checks the spoken words with Whisper, and prioritizes the fewest word errors. Among takes with equal word errors and ECAPA similarity within 0.045 of the best, new profiles also compare tone color, pitch, pitch range and speaking pace. Normal tone can use internal pauses when both clips contain at least four seconds from first to last speech. Expressive tones allow larger pitch shifts, leave wider pitch ranges and dramatic pauses alone, and give pace less weight. Older matching profiles use pace within 0.025 of the best similarity. The winning waveform keeps its original pitch, timing and sample rate. The worker uses a temporary directory for scoring and removes the copies on exit. The extra checks take time, because it scores four takes.

In Voice evaluation, use **Take selection** to compare a matching run against a default run using the same inputs. Only the cloning reference and requested script guide selection. Test recordings are reserved for measurement. Whisper and ECAPA both participate in selection, so their scores can favor selected takes. Check **To real** and use blind listening to judge the voice and delivery.

## Voice evaluation

Studio can test a new clone against separate recordings of the same speaker. The optional evaluator has its own Python environment. Set up Caramel and the AudioVAE encoder above first. Run these commands once from the project directory.

```bash
uv venv --python 3.12 .venv-eval
uv pip install --python .venv-eval/bin/python -r requirements-eval.txt
.venv-eval/bin/python evaluation_models.py --download
```

This downloads about 230 MB of model files for [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) and [Whisper base.en](https://huggingface.co/Systran/faster-whisper-base.en). Recording analysis runs locally on the CPU. The regular Studio environment still handles speech generation.

In **Voice evaluation**, turn on **Compare all four takes** to evaluate a temporary clone or compare up to two saved profiles. Upload a reference to listen against. Same-speaker test readings and different-speaker controls are optional. A saved diagnostic keeps the native takes and a level-matched listening copy. Use **Blind test** to rate identity, naturalness and delivery, then choose favorites or mark ties. When comparing two profiles, the test also plays their selected takes as unlabeled pairs. The report identifies which takes Default and Voice match chose from the same batch. The report shows selection scores for diagnosis. Recognition and speaker scores are useful for troubleshooting, and listening determines whether the expression sounds lifelike.

Start `.venv/bin/python web.py` and open [Voice evaluation](http://127.0.0.1:7860/evaluate). If you started Studio with `--port 7861`, use [Voice evaluation on port 7861](http://127.0.0.1:7861/evaluate) instead.

1. Use your own voice or a speaker who has agreed to cloning and evaluation. Record about 12 seconds of natural English speech for the reference. Studio uses the full file (1–60 seconds, or up to 30 when providing a transcript) to create a temporary voice. It leaves your saved voice profiles alone.
2. Record one to six **different** sentences, one file per sentence (1–30 seconds each). Keep the same microphone and room. Try a question, a conversational line and a longer sentence. Use mono or stereo WAV or FLAC, 8–192 kHz, up to 45 MB combined. Keep each test clip separate from the reference, including when trimming longer recordings.
3. Enter the exact words and tone for each line. Choose one to three clone versions. For Caramel, each seed starts a separate set of four takes at 16 steps. Each built-in voice reads the same line with the first seed. Leave the page open during generation and scoring.
4. Choose **Blind test** before showing a listener the report. Play the reference and each randomized clip (shortcuts: `Space` plays/pauses the test clip, `R` plays/pauses the reference, and `1`–`5` rates the next unanswered question). Rate resemblance, naturalness and delivery from 1 to 5. Ratings are anonymous and saved only when a listener finishes. Start a new session for each listener. For accent or phrasing that matters to you, include listeners familiar with the speaker.
5. Open **Report** to listen side by side. Repeat with the same test recordings, text, tones and seeds when comparing changes. Use descriptive run names to track which condition changed.

### Reading the results

- **Speaker similarity** is the cosine of two 192-dimensional speaker embeddings. Compare the clone's scores to the real speaker's readings and the two built-in controls. The latter are examples of other voices, not a population baseline. The score has no universal passing threshold. The summary uses the cloning reference. The **To real** column uses the separate recording of the same sentence. Shared words can affect that score.
- **Pitch** uses Praat's voiced estimates from 65 to 500 Hz. The table shows the median and the 10th–90th percentile range. **Pace** divides the normalized script word count by the duration after trimming edge silence. **Pauses** count internal quiet stretches of at least 200 ms. Noise, long breaths and missing words can skew these estimates.
- **Word error** counts inserted, deleted and substituted words after English text normalization, divided by the number of expected words. The report pools counts across clips. Check Whisper's transcript against the audio. Recognition errors, accent and nonliteral readings can all raise this number. It does not directly grade pronunciation.
- **Listening scores** average completed sessions and clips per source. Compare these with the automated measures. A single speaker or sentence is only a spot check.

Studio saves volume-adjusted, trimmed 16 kHz mono copies, scripts, transcripts, model revisions, measurements and anonymous ratings under `evaluations/<run-id>/`. Keep that directory private. **Delete** removes a run from this Mac, leaving the original files alone. These files and `.venv-eval/` are ignored by Git.

## Voice cloning results

The [project handoff](docs/PROJECT_HANDOFF.md#voice-cloning-phases) records the reference preview, four-take evaluation, generation comparisons and selection experiments. Saved blind tests are available in **Voice evaluation** on the Mac that ran them. Use **Add a voice** to preview a reference and **Compare all four takes** to evaluate new voices or compare saved profiles.

## how fast it is

To try another take in the web app, increase **Seed** by one and press **Generate**.
With the default four takes, seed 697 uses seeds 697 through 700. Seed 698 can reuse
three finished takes and generate just seed 701. Caramel scores all four again, so
the same take may still win. Increase the seed by four for four fresh takes.

The web app and a reused Python engine keep just the last render in memory
(up to 16 MiB of audio and features). An identical request writes a new WAV from
that render. Changing the text, voice, tone, guidance, steps or take count starts
fresh. Changing only the pace can reuse the same takes unless Relaxed adds or removes a delivery instruction. Separate CLI invocations don't share this cache.

For a quick draft, run `.venv/bin/python caramel.py --fast "How was your trip?"`.
The default uses 16 steps and selects from four takes. Drafts can sound less consistent because they use fewer steps and skip that selection. Both modes save a mastered 48 kHz WAV.
You can override either draft setting with `--steps` or `--best-of`. In Python, use `engine.generate(text, steps=7, best_of=1)`.

Original benchmarks on a MacBook Pro with an M3 Pro chip:

| text | audio | time to make it (default, four takes) | with `--best-of 1` |
| --- | ---: | ---: | ---: |
| 5 words | about 2 s | 4.5 s | 2.8 s |
| 14 words | about 3.5 s | 7.7 s | 3.5 s |
| 32 words | about 9 s | 17.7 s | 9.6 s |

So one take is ready in about the time it takes to play, and the default takes about twice as long.

If you stream it from Python, **you hear the first sound after about 0.2 seconds**, and it makes audio almost twice as fast as it plays. Streaming makes one quicker take, so it skips the "keep the cleanest one" step.

It used up to 5.3 GB of memory in these tests. Each time is the average of six runs, after the model has loaded.

## how good it is

The following benchmarks predate the speaking pace control. We had each voice read 90 passages, almost 20,000 words in total. A speech recognizer wrote down what it heard, and we compared that with the original text. These are all first attempts, nothing was retried or picked by hand.

| | female | male | both |
| --- | ---: | ---: | ---: |
| words it got wrong | 3.06% | 4.13% | **3.60%** |
| naturalness (UTMOS, 1 to 5) | 3.70 | 3.78 | **3.74** |
| words per minute | 206 | 205 | 206 |

UTMOS is a model that predicts how natural a recording sounds to people. Higher is better.

Here's the same test split by what it was reading:

| | words tested | words it got wrong | naturalness |
| --- | ---: | ---: | ---: |
| scripted calls | 1,420 | 1.5% | 4.08 |
| essays | 5,756 | 1.6% | 3.32 |
| everyday calls | 2,552 | 1.6% | 3.80 |
| short exchanges | 990 | 2.1% | 3.81 |
| new conversations | 3,726 | 2.2% | 3.86 |
| long replies | 4,944 | 8.5% | 3.33 |
| numbers and letters | 304 | 10.2% | 3.89 |

### what it's bad at

- **Long replies.** They cause 59% of all the mistakes. Short exchanges do much better, so split long text into shorter pieces.
- **Numbers and letters.** It gets about 1 in 10 wrong, so listen back to phone numbers and codes.
- **Other languages.** It only speaks English.

We haven't compared it side by side with other voice models yet. "State-of-the-art" is what we believe after listening to it a lot, so [have a listen](https://cloudy.so/caramel) and decide for yourself.

## use it from python

```python
from caramel import CaramelEngine

engine = CaramelEngine()
path, seconds, took = engine.generate(
    "Honestly, you can make me say anything.",
    voice="caramel-2-female",
    style="happy",
)
```

To play audio while it's still being made, use `engine.stream(text, voice)`. It gives you chunks of 48 kHz mono audio.

For several **independent lines**, use `generate_many`. With the default settings it
processes up to four lines together. Each line keeps its own four takes, stop
decisions and selection. Results are in input order, and the time for each file
is measured from the start of the batch.

```python
results = engine.generate_many(["Good morning!", "Ready for another cup of coffee?"])
for path, seconds, elapsed in results:
    print(path, seconds, elapsed)
```

If a paragraph should sound like one continuous delivery, pass it to `generate`.
The Metal optimizations in `caramel_metal.py` run automatically. Keep that file
next to `caramel.py` when copying the project.

## use it in your browser

```bash
.venv/bin/python web.py
```

Open http://127.0.0.1:7860 (pass `--port 7861` if port 7860 is already in use), type some text, pick a voice and a tone, and press Generate. It works offline too.
Use **Fast draft** to try a line with one take and 7 steps. **Generate** still uses your selected sampling options.

Check **One WAV per line** and press **Generate** to save each nonempty line
separately. Leave **Best of** at 4 to run lines together. Other take counts and
**Fast draft** process the lines sequentially.

Studio saves your draft script and settings in browser `localStorage`, supports light and dark modes on both `/` and `/evaluate`, and lets you delete custom voices and generated recordings with an in-page confirmation dialog. Generation metadata (tone, mode, `wpm`, seed, and script snippet) is stored in `generations/.metadata.json` without modifying the WAV files. UI changes in `studio/index.html` only need a browser refresh; Python changes require restarting `web.py`.

Use **Add a voice** to clone a recording, as described above.

## license

Apache 2.0. You can use it, change it, fine-tune it and sell things made with it. If you share the model or something built from it, keep the [LICENSE](LICENSE) and [NOTICE](NOTICE) files and credit [Cloudy](https://cloudy.so).

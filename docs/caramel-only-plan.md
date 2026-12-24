# Caramel-only voice cloning

This is the historical plan. See [the project handoff](PROJECT_HANDOFF.md) for the current state.

Studio will use Caramel as its only speech engine. People can add a voice from a recording alone or include the exact words they spoke. The goal is to simplify cloning while preserving Caramel’s expressive delivery.

## In scope

- Remove Qwen from the active project and keep the Caramel features together in Studio.
- Move Qwen’s weights, runtime and dedicated code into a new folder outside the project. Preserve them for future use.
- Delete the saved `jess` profile during implementation. Leave it out of the archive and skip conversion. Keep the separate `jess2` voice and recordings in the Studio generation library.
- Keep both ways to create a Caramel voice. A blank transcript must work.
- Remove experimental fine-tuning entirely. This includes per-voice adjustments and both shared training experiments. Remove their controls, API options, command-line flags, training scripts, learned adjustments, cached training data and tuning-only tests. Keep Caramel’s original model weights unchanged.
- Clear all existing evaluation runs, scores, listener votes, comparison reports and generated test clips. Studio should open with an empty test history and no links to old reports. Keep the tools for fresh Caramel evaluations and automated software checks.
- Delete the 28-second reference recording stored in the `take 1` evaluation with the rest of that run. Do not save a separate copy or include it in the archive.

## Proposed voice creation flow

Replace the [engine menu](../studio/index.html#L580) with one form. Enter a name, choose a local recording and optionally enter the exact words spoken. Caramel picks the method from the transcript. Apply the same rule to Studio, the API, the command line and new evaluations.

| What the user provides | What Caramel does |
| --- | --- |
| Recording with no transcript, an empty field or spaces | Use the audio alone. Keep the existing length control for voice creation, with a 12-second default and a 1–60 second range. |
| Recording with a transcript | Use the whole clip, 1–30 seconds and up to 600 characters. Hide the length control. Explain over-limit inputs before saving. Never silently cut speech or discard the transcript. |

Normal tone uses the transcript when provided. Expressive tones keep their current audio-only behavior. Explain this in Studio. Voice match stays optional and chooses among generated takes without training the model.

## Implementation plan

### 1. Record what must survive

Inventory the files while Studio is idle. Record checksums for Qwen’s weights, the original Caramel weights, `jess2` and the saved Studio generations. The [current profile loader](../caramel.py#L123) can use `jess2` without conversion. It contains only standard Caramel data.

Capture a short baseline with a fixed script and seed for both cloning methods. Use temporary test files outside Studio history. Keep the existing local code edits intact.

### 2. Move Qwen outside the project and verify the archive

Use the proposed sibling directory `/Users/rituparna/Projects/caramel-2-qwen-archive/`. Preserve relative paths for the model and speech tokenizer, Python environment, requirements, Qwen module and Qwen-specific tests. Save the Qwen integration changes from shared files separately so those files can stay in the project.

Record the original paths, checksums and restoration instructions. A moved Python environment may need to return to its original path or be rebuilt. Exclude voices, evaluation recordings and generated audio from this archive. Never overwrite an earlier archive. Check the inventory and weights before continuing. If verification fails, restore the moved files before any cleanup.

### 3. Simplify Caramel and reconnect Studio

Remove Qwen and both kinds of experimental training from voice creation, saved profile handling, speech generation, the API and the command line. Retire the training modules and flags. Return a clear error for requests that still explicitly ask for a retired feature. Keep the audio encoder, original speech model, expressive tones, Voice match and evaluation models.

Use the flow above in Add a voice and Voice evaluation. The [current evaluation code](../evaluation.py#L105) sends the transcript to Qwen alone. Pass it to Caramel when building the temporary evaluation voice. Remove obsolete comparison links, routes and report builders. Update setup instructions, examples and tests.

### 4. Verify the replacement before deleting data

- Start Studio with Qwen outside the project. Create, save and reload temporary voices with and without a transcript. Test blank input, spaces, invalid lengths and a complete transcribed clip longer than 12 seconds.
- Compare the same script and seed with the baseline for voice, wording, timing and expression. Check normal and expressive tones, both built-in voices, `jess2` and Voice match. Similarity scores alone cannot establish naturalness.
- Run a fresh evaluation for each method in a temporary location. Check playback and results. Verify that the transcript reaches Caramel.
- Keep the automated checks for transcript handling and tone selection from mixed test files. Run the remaining suite and check for references to retired code. Resolve any failures before clearing user data.

### 5. Clear the agreed data and check the final state

Delete the `jess` profile and the old evaluation runs, including the stored `take 1` recording, reports, votes and test audio. Remove the retired experiments’ downloaded training samples, cached features and learned adjustments. Limit deletion to these files. Leave recordings outside the project alone.

Remove temporary test outputs. Restart Studio and confirm that the evaluation history is empty, the voice list contains the built-in voices and `jess2`, and no retired controls remain. Recheck the archive and confirm the protected files from step 1 are unchanged.

## Deferred

- Decide later whether to settle on one way of creating a voice. For now, the transcript stays optional.

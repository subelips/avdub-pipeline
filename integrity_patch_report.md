# Integrity patch verification report

Date: 2026-12-18. Repository: `subelips/avdub-pipeline`.

## Scope

This patch hardens **structural integrity and fail-closed behavior** across the
localization pipeline. It does **not** and cannot guarantee absolute semantic
accuracy of ASR, OCR, translation, voice attribution, or dubbing. Those remain
statistical model outputs that require human review against the source.

## Bugs found and fixed

1. **FFmpeg silence bug (confirmed live).** `aresample=48000` applied to an
   already-48 kHz TTS clip inside `build_filter_script` produced a silent final
   mix. Isolated A/B: identical graph with `aresample` peaked 0.0000; without it
   peaked 0.3547. Fix: TTS clips are written at a fixed 48 kHz (resampling the
   engine output when needed) and the graph asserts the rate with
   `aformat=sample_rates=48000`. A live mux test now decodes the marker tone at
   ~1.8 kHz and confirms the full 4 s video tail.

2. **No independent stage gates.** Perception, translation, and synthesis are
   now re-checked independently. A stale or unresolved upstream state cannot be
   silently translated or dubbed. Synthesis verifies a SHA-256 fingerprint of
   the perception state.

3. **Silent skipping/fallbacks.** Empty translations were skipped, missing
   speakers defaulted to `SPK_01`, NLLB fallback silently changed license
   terms, and source corrections could be applied unreviewed. All now fail
   closed: empty lines and missing references block synthesis; NLLB requires
   `ALLOW_NONCOMMERCIAL_MT_FALLBACK=true`; model source corrections are stored
   as proposals only.

4. **VFR timestamp errors.** OCR and VLM frame selection used `frame_index / fps`,
   invalid on variable-frame-rate video. A new `media_timeline` module reads real
   frame PTS via ffprobe; OCR and VLM frames are quantized onto real PTS and the
   decoded frame index is rechecked before inference. Non-monotonic, duplicate,
   or offset-start timestamps fail closed.

5. **Subtle timing/data faults.** NaN/negative/duplicate clip indexes and
   durations are rejected; full-precision tempo/trim values prevent rounding
   from shortening speech; TTS stereo layouts no longer risk averaging away the
   sample axis; empty/silent TTS output is rejected; subtitle cues that collapse
   at millisecond precision are rejected; Vietnamese subtitles use the Vietnamese
   character name.

6. **Dialogue/identity integrity.** ASR word preservation is verified (no lost,
   duplicated, or shifted words); overlapping/empty cues and words outside their
   cue are rejected; an artificial 0.1 s minimum cue extension was removed;
   overlapping speaker turns now abstain; OCR cue matching checks both bbox
   corners and prevents one frame from consuming a label twice; tied VLM label
   votes abstain; a missing/duplicate speaker registry blocks downstream work.

7. **NLLB license guard** made explicit and configurable via `.env.example` and
   the Kaggle environment allow-list.

## Verification

| Check | Result |
|---|---|
| Regression suite (`python3 -m unittest discover -s tests -v`) | **53/53 passed** |
| `git diff --check` | clean |
| Live FFmpeg mux: speech marker at ~1.8 kHz | preserved |
| Live FFmpeg mux: full 4 s video/audio tail | preserved |
| Live VFR PTS probe | non-uniform positive PTS preserved |
| Real unresolved refinement data | correctly blocked (`unresolved_speaker`, `transcript_review`, `narration_review`, `identity_registry_mismatch`, …) |

A new CI workflow `.github/workflows/integrity_tests.yml` runs the model-free
and FFmpeg CPU regressions on every push/PR touching the affected code.

## Honest boundaries

- Counts, fingerprints, and flags prove **consistency**, not correctness of the
  recognized words, translated meaning, or speaker identity.
- 44 of 55 lines remain reference-supported speaker **candidates**, not verified
  ground truth; 11 remain explicitly unresolved.
- No new Kaggle run, translation, dubbing, or final video was produced by this
  patch. T4/PaddleOCR GPU compatibility and full TTS quality remain unverified.
- "Absolutely accurate" is not achievable for statistical localization models;
  this patch guarantees the system **refuses to hide uncertainty or emit
  structurally broken output** instead.

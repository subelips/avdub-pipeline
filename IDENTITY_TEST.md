# End-to-end character attribution test

## Benchmark and outputs

The operator reports **55 dialogue lines and 3 speakers** in the 122.578-second Chinese test video. The speaker count is an explicit clustering constraint. The dialogue count is a comparison target, not a command to insert or remove dialogue.

The original `e2e-perception-001` job remains unchanged. A separate `e2e-character-lock` job is used for the upgraded run.

The pipeline uses only these Kaggle kernel names: `perception`, `translation`, `synthesis`.

## Perception

- Whisper word timestamps are refined using speech pauses, WavLM speaker turns, and corroborated OCR subtitle transitions.
- `microsoft/wavlm-base-plus-sv` is a speaker-trained X-vector model, replacing pooled generic ASR hidden states.
- EasyOCR reads Simplified Chinese and English from the entire image, including side labels.
- YuNet detects faces; SFace assigns anonymous episode-local IDs across shots. Face count need not equal voice count: listeners may appear without speaking.
- A global, one-to-one speaker-to-face assignment uses repeated lower-face motion evidence. Weak or ambiguous links remain null.
- Qwen2.5-VL categorizes actual OCR cues as `dialogue`, `character_info`, `time`, `location`, `narration`, `title`, `watermark`, or `unknown`.
- Character names require explicit OCR character-introduction evidence. Ordinary forms of address, inferred names, real-person identification and guesses are excluded.

Each dialogue line preserves timestamps, source ASR indices, speaker ID/confidence, face ID/confidence/status, character name/evidence status, visible faces and overlapping OCR labels.

## Translation

Qwen2.5-7B-Instruct translates into Vietnamese. Identity IDs and timestamps are passed through unchanged. Distinct audio speakers are never merged by similar appearance descriptions. OCR metadata is not synthesized as speech. Translation errors fail visibly instead of passing Chinese text off as Vietnamese. Over-budget translations are flagged, not silently cut.

## Synthesis

The verified `vieneu` SDK uses `Vieneu(mode="v3turbo")`, `add_voice(name, reference)` and `infer_batch(texts, voice=name)`. The run uses ONNX fp32 for dependable T4 compatibility; it does not claim GPU TTS acceleration. Missing reference voices or missing TTS clips fail visibly.

FFmpeg uses `atempo = generated_duration / target_duration`, within the configured bounds. Trimming/padding is measured per line and requires review. Outputs include the dubbed MP4, Vietnamese/source SRT files, dialogue manifest and validation JSON.

## Regression tests

Run `python3 -m unittest discover -s tests -v`.

Seven CPU-only tests cover dialogue text preservation, benchmark deltas without fabricated lines, ambiguous identity abstention, global face locks, no translation speaker merges, the corrected tempo formula, and SRT timecodes.

## Acceptance and limitations

Matching 55 lines or 3 clusters does **not** prove correct attribution. Timestamped reference dialogue with speaker/name annotations is needed to measure segmentation error, diarization error, OCR accuracy and face-link accuracy. Automatic names/face links without sufficient evidence remain unresolved for human review. On-screen narration labels are separate from unverified off-screen narrator identity.

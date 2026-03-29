# TTS Metrics Pipeline

Small uv-managed pipeline for validating TTS metrics with NeMo.

## Setup

```bash
uv sync
```

## Prepare a small AISHELL-3 sample set

```bash
uv run python prepare_aishell3_eval.py
```

This creates:
- `datasets/aishell3_test5.jsonl`
- downloaded sample audio under `datasets/aishell3_hf/`

## Run evaluation

```bash
uv run python run_aishell3_eval.py
```

Results are written to:
- `datasets/aishell3_test5_results.jsonl`

## Notes

- Current validation uses the same audio for `hyp_audio` and `ref_audio`, so WER/CER should be 0 and speaker similarity should be ~1.
- For real evaluation, replace `hyp_audio` with actual TTS outputs while keeping `ref_audio` as the reference speech.

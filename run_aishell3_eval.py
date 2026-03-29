#!/usr/bin/env python3
import json
import subprocess
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
JSONL = PROJECT_DIR / "datasets" / "aishell3_test5.jsonl"
OUT = PROJECT_DIR / "datasets" / "aishell3_test5_results.jsonl"
TMP = PROJECT_DIR / "datasets" / "_tmp_eval_texts"
NEMO_EVAL = PROJECT_DIR / "nemo_tts_eval.py"
TMP.mkdir(parents=True, exist_ok=True)

rows = [json.loads(line) for line in JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
results = []
for idx, row in enumerate(rows):
    text_path = TMP / f"sample_{idx}.txt"
    text_path.write_text(row["text"], encoding="utf-8")
    cmd = [
        "python", str(NEMO_EVAL),
        "--text", str(text_path),
        "--tts-audio", row["hyp_audio"],
        "--speaker-audio", row["ref_audio"],
        "--asr-model", "stt_zh_citrinet_512",
        "--speaker-model", "nvidia/speakerverification_en_titanet_large",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PROJECT_DIR))
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    json_start = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith("{")), None)
    json_text = "\n".join(lines[json_start:]) if json_start is not None else ""
    if proc.returncode != 0 or not json_text:
        results.append({"index": idx, **row, "error": proc.stderr or proc.stdout})
        continue
    try:
        data = json.loads(json_text)
    except Exception:
        results.append({"index": idx, **row, "error": proc.stderr or proc.stdout})
        continue
    results.append({"index": idx, **row, **data})

with OUT.open("w", encoding="utf-8") as f:
    for item in results:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

summary = {
    "count": len(results),
    "ok": sum(1 for r in results if "error" not in r),
    "errors": sum(1 for r in results if "error" in r),
}
oks = [r for r in results if "error" not in r]
if oks:
    summary["avg_wer"] = sum(r["wer"] for r in oks) / len(oks)
    summary["avg_cer"] = sum(r["cer"] for r in oks) / len(oks)
    summary["avg_speaker_cosine_similarity"] = sum(r["speaker_cosine_similarity"] for r in oks) / len(oks)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print(f"results_file={OUT}")

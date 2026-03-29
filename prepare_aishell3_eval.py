#!/usr/bin/env python3
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

PROJECT_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJECT_DIR / "datasets"
LOCAL_DIR = OUT_DIR / "aishell3_hf"
JSONL_PATH = OUT_DIR / "aishell3_test5.jsonl"
REPO_ID = "AISHELL/AISHELL-3"

OUT_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_DIR.mkdir(parents=True, exist_ok=True)
content_path = Path(hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename="test/content.txt", local_dir=str(LOCAL_DIR)))

rows = []
with content_path.open("r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 5:
            break
        utt, content = line.strip().split("\t", 1)
        tokens = content.split()
        chinese_chars = tokens[::2]
        text = "".join(chinese_chars)
        speaker = utt[:7]
        rel_audio = f"test/wav/{speaker}/{utt}"
        audio_path = Path(hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=rel_audio, local_dir=str(LOCAL_DIR)))
        rows.append({
            "hyp_audio": str(audio_path),
            "ref_audio": str(audio_path),
            "text": text,
        })

with JSONL_PATH.open("w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(JSONL_PATH)
for row in rows:
    print(json.dumps(row, ensure_ascii=False))

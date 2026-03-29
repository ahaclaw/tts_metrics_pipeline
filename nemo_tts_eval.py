#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from jiwer import cer, wer


def normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def main():
    parser = argparse.ArgumentParser(description="Compute WER/CER and speaker similarity for TTS audio using NeMo.")
    parser.add_argument("--text", required=True, help="Path to reference text file.")
    parser.add_argument("--tts-audio", required=True, help="Path to synthesized TTS audio file.")
    parser.add_argument("--speaker-audio", required=True, help="Path to reference speaker audio file.")
    parser.add_argument("--asr-model", default="nvidia/parakeet-tdt-0.6b-v2", help="NeMo ASR model name.")
    parser.add_argument("--speaker-model", default="nvidia/speakerverification_en_titanet_large", help="NeMo speaker model name.")
    args = parser.parse_args()

    text_path = Path(args.text)
    tts_audio_path = Path(args.tts_audio)
    speaker_audio_path = Path(args.speaker_audio)

    if not text_path.exists():
        raise FileNotFoundError(f"Reference text not found: {text_path}")
    if not tts_audio_path.exists():
        raise FileNotFoundError(f"TTS audio not found: {tts_audio_path}")
    if not speaker_audio_path.exists():
        raise FileNotFoundError(f"Speaker audio not found: {speaker_audio_path}")

    reference_text = normalize_text(text_path.read_text(encoding="utf-8"))

    from nemo.collections.asr.models import ASRModel, EncDecSpeakerLabelModel

    asr_model = ASRModel.from_pretrained(model_name=args.asr_model)
    asr_output = asr_model.transcribe([str(tts_audio_path)])
    if isinstance(asr_output, tuple):
        asr_output = asr_output[0]
    predicted_item = asr_output[0]
    if isinstance(predicted_item, list):
        predicted_item = predicted_item[0]
    if hasattr(predicted_item, "text"):
        predicted_text = normalize_text(predicted_item.text)
    else:
        predicted_text = normalize_text(str(predicted_item))

    spk_model = EncDecSpeakerLabelModel.from_pretrained(model_name=args.speaker_model)
    emb_tts = spk_model.get_embedding(str(tts_audio_path))
    emb_ref = spk_model.get_embedding(str(speaker_audio_path))

    if emb_tts.ndim == 1:
        emb_tts = emb_tts.unsqueeze(0)
    if emb_ref.ndim == 1:
        emb_ref = emb_ref.unsqueeze(0)

    speaker_cosine_similarity = float(F.cosine_similarity(emb_tts, emb_ref).mean().item())

    result = {
        "reference_text": reference_text,
        "predicted_text": predicted_text,
        "wer": wer(reference_text, predicted_text),
        "cer": cer(reference_text, predicted_text),
        "speaker_cosine_similarity": speaker_cosine_similarity,
        "asr_model": args.asr_model,
        "speaker_model": args.speaker_model,
        "tts_audio": str(tts_audio_path),
        "speaker_audio": str(speaker_audio_path),
        "text": str(text_path),
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

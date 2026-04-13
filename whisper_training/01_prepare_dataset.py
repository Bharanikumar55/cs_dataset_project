#!/usr/bin/env python3
"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  STEP 1 — Dataset Preparation for Whisper Fine-Tuning
  ─────────────────────────────────────────────────────
  Reads your existing splits/ JSONL files from generate_dataset_v2.py
  and produces a HuggingFace DatasetDict that Whisper's trainer
  can consume directly.

  What this script does:
    1. Loads train / validation / test JSONL manifests
    2. Verifies every audio file exists and is readable
    3. Resamples audio to 16 kHz if needed
    4. Extracts log-mel features using WhisperFeatureExtractor
    5. Tokenises transcripts using WhisperTokenizer
    6. Saves the processed DatasetDict to disk (arrow format)
       so training can start immediately without re-processing

  Run:
    python 01_prepare_dataset.py \
        --dataset_dir ./te_en_dataset_v2 \
        --output_dir  ./whisper_data \
        --model_name  openai/whisper-small \
        --language    te
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os
import json
import argparse
import logging
from pathlib import Path

import numpy as np
import librosa
from tqdm import tqdm
from datasets import Dataset, DatasetDict, Audio
from transformers import WhisperFeatureExtractor, WhisperTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

TARGET_SR = 16_000   # Whisper always expects 16 kHz

# ─────────────────────────────────────────────────────────────────────────────
#  1.  Load JSONL split into a flat list of dicts
# ─────────────────────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ─────────────────────────────────────────────────────────────────────────────
#  2.  Load + validate audio, resample to 16 kHz
# ─────────────────────────────────────────────────────────────────────────────

def load_audio(path: str) -> np.ndarray | None:
    """Load a WAV file as float32 numpy array at 16 kHz.
    Returns None if the file is missing or unreadable."""
    if not os.path.exists(path):
        return None
    try:
        audio, _ = librosa.load(path, sr=TARGET_SR, mono=True)
        return audio
    except Exception as e:
        log.warning(f"Cannot load {path}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  3.  Build a HuggingFace Dataset from JSONL records
# ─────────────────────────────────────────────────────────────────────────────

def jsonl_to_hf_dataset(records: list[dict], split_name: str) -> Dataset:
    """
    Convert flat JSONL records to a HuggingFace Dataset with columns:
        audio_array  — numpy float32 array (16 kHz)
        sampling_rate — always 16000
        text         — transcript string
        sample_id    — unique identifier
        domain       — domain label
        mixing_type  — telugu_dominant / balanced / english_dominant
    """
    audio_arrays  = []
    sampling_rates = []
    texts         = []
    sample_ids    = []
    domains       = []
    mixing_types  = []

    skipped = 0
    for rec in tqdm(records, desc=f"  Loading {split_name} audio"):
        audio = load_audio(rec["audio"])
        if audio is None:
            skipped += 1
            continue
        audio_arrays.append(audio)
        sampling_rates.append(TARGET_SR)
        texts.append(rec["text"])
        sample_ids.append(rec.get("sample_id", ""))
        domains.append(rec.get("domain", "unknown"))
        mixing_types.append(rec.get("mixing_type", "unknown"))

    log.info(f"  {split_name}: loaded {len(audio_arrays)}, skipped {skipped}")

    return Dataset.from_dict({
        "audio_array":   audio_arrays,
        "sampling_rate": sampling_rates,
        "text":          texts,
        "sample_id":     sample_ids,
        "domain":        domains,
        "mixing_type":   mixing_types,
    })


# ─────────────────────────────────────────────────────────────────────────────
#  4.  Feature extraction + tokenisation
# ─────────────────────────────────────────────────────────────────────────────

def make_prepare_fn(feature_extractor: WhisperFeatureExtractor,
                    tokenizer: WhisperTokenizer,
                    max_audio_len_sec: float = 30.0):
    """
    Returns a map() function that converts raw audio arrays + text into
    the exact tensors Whisper's Seq2SeqTrainer expects:
        input_features  — log-mel spectrogram [80, 3000]
        labels          — token ids with padding replaced by -100
    """
    max_samples = int(max_audio_len_sec * TARGET_SR)

    def prepare(batch):
        audio = batch["audio_array"]

        # Trim or pad to Whisper's 30-second window
        if len(audio) > max_samples:
            audio = audio[:max_samples]

        # Log-mel spectrogram
        inputs = feature_extractor(
            audio,
            sampling_rate=TARGET_SR,
            return_tensors="np"
        )
        batch["input_features"] = inputs.input_features[0]   # shape [80, 3000]

        # Tokenise transcript
        # Whisper adds language + task tokens automatically via forced_decoder_ids
        label_ids = tokenizer(batch["text"]).input_ids
        # Replace padding token id with -100 so loss ignores it
        batch["labels"] = [
            lid if lid != tokenizer.pad_token_id else -100
            for lid in label_ids
        ]
        return batch

    return prepare


# ─────────────────────────────────────────────────────────────────────────────
#  5.  Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace):
    splits_dir = os.path.join(args.dataset_dir, "splits")
    out_dir    = args.output_dir
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # ── Load splits ───────────────────────────────────────────────────────
    log.info("Loading JSONL splits …")
    raw = {}
    for split in ["train", "validation", "test"]:
        path = os.path.join(splits_dir, f"{split}.jsonl")
        if not os.path.exists(path):
            log.warning(f"  {path} not found, skipping")
            continue
        raw[split] = load_jsonl(path)
        log.info(f"  {split}: {len(raw[split])} records")

    # ── Build HF datasets ─────────────────────────────────────────────────
    log.info("Converting to HuggingFace Dataset …")
    hf = {}
    for split, records in raw.items():
        hf[split] = jsonl_to_hf_dataset(records, split)

    dataset_dict = DatasetDict(hf)
    log.info(f"DatasetDict:\n{dataset_dict}")

    # ── Load Whisper components ───────────────────────────────────────────
    log.info(f"Loading feature extractor and tokenizer: {args.model_name}")
    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.model_name)
    tokenizer = WhisperTokenizer.from_pretrained(
        args.model_name,
        language=args.language,   # "te" for Telugu, "en" for English
        task="transcribe"
    )

    # ── Process dataset ───────────────────────────────────────────────────
    log.info("Extracting features and tokenising transcripts …")
    prepare_fn = make_prepare_fn(feature_extractor, tokenizer)

    processed = dataset_dict.map(
        prepare_fn,
        remove_columns=["audio_array", "sampling_rate"],  # save disk space
        desc="Preprocessing",
        num_proc=args.num_proc,
    )
    log.info(f"Processed dataset:\n{processed}")

    # ── Save to disk ──────────────────────────────────────────────────────
    log.info(f"Saving processed dataset → {out_dir}")
    processed.save_to_disk(out_dir)

    # Also save tokenizer and feature extractor alongside dataset
    feature_extractor.save_pretrained(os.path.join(out_dir, "feature_extractor"))
    tokenizer.save_pretrained(os.path.join(out_dir, "tokenizer"))

    log.info("Dataset preparation complete.")
    log.info(f"  Train    : {len(processed['train'])} samples")
    if "validation" in processed:
        log.info(f"  Val      : {len(processed['validation'])} samples")
    if "test" in processed:
        log.info(f"  Test     : {len(processed['test'])} samples")
    log.info(f"  Saved to : {out_dir}")
    log.info("")
    log.info("Next step:")
    log.info("  python 02_train_whisper.py --processed_data_dir ./whisper_data \\")
    log.info("      --model_name openai/whisper-small --output_dir ./whisper_finetuned")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Prepare Telugu-English dataset for Whisper fine-tuning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--dataset_dir",  default="./te_en_dataset_v2",
                   help="Root directory output by generate_dataset_v2.py")
    p.add_argument("--output_dir",   default="./whisper_data",
                   help="Where to save the processed HuggingFace DatasetDict")
    p.add_argument("--model_name",   default="openai/whisper-small",
                   help="Whisper variant: tiny / base / small / medium")
    p.add_argument("--language",     default="te",
                   help="Primary language hint for Whisper (te=Telugu, en=English)")
    p.add_argument("--num_proc",     type=int, default=1,
                   help="Parallel workers for dataset.map() — set 1 on Windows")
    main(p.parse_args())

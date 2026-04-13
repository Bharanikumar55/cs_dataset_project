#!/usr/bin/env python3
"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  STEP 3 — Evaluate Fine-Tuned Whisper Model
  ────────────────────────────────────────────
  Metrics computed:
    • WER  — Word Error Rate (primary ASR metric, lower = better)
    • CER  — Character Error Rate (useful for script-mixed output)
    • Per-domain WER breakdown (office / college / daily_life / etc.)
    • Per-mixing-type WER breakdown (telugu_dominant / balanced / english_dominant)
    • Sample-level predictions exported to CSV for manual inspection

  Run:
    python 03_evaluate.py \
        --model_dir ./whisper_finetuned \
        --processed_data_dir ./whisper_data \
        --split test \
        --output_dir ./eval_results
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os
import json
import argparse
import logging
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from datasets import load_from_disk
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import evaluate

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")


# ─────────────────────────────────────────────────────────────────────────────
#  Decode model predictions for a full dataset split
# ─────────────────────────────────────────────────────────────────────────────

def run_inference_on_dataset(model, processor, dataset, device, batch_size=8):
    """
    Runs batch inference on a HuggingFace dataset split.
    Returns list of (prediction_str, reference_str) tuples.
    """
    model.eval()
    all_preds  = []
    all_refs   = []

    # Iterate in batches
    indices = list(range(len(dataset)))
    for start in tqdm(range(0, len(indices), batch_size), desc="  Evaluating"):
        batch_idx = indices[start : start + batch_size]
        batch     = dataset.select(batch_idx)

        # input_features: list of [80, 3000] arrays → tensor [B, 80, 3000]
        input_features = torch.tensor(
            np.array(batch["input_features"]), dtype=torch.float32
        ).to(device)

        with torch.no_grad():
            predicted_ids = model.generate(
                input_features,
                max_new_tokens=225,
                # Forced decoder ids set language + task tokens
                forced_decoder_ids=processor.get_decoder_prompt_ids(
                    language=None, task="transcribe"
                ),
            )

        # Decode predictions
        preds = processor.tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)

        # Decode references (labels have -100 for padding)
        label_ids = np.array(batch["labels"])
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        refs = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        all_preds.extend([p.strip() for p in preds])
        all_refs.extend([r.strip() for r in refs])

    return all_preds, all_refs


# ─────────────────────────────────────────────────────────────────────────────
#  Compute WER / CER
# ─────────────────────────────────────────────────────────────────────────────

def compute_wer_cer(preds, refs):
    wer = 100 * wer_metric.compute(predictions=preds, references=refs)
    cer = 100 * cer_metric.compute(predictions=preds, references=refs)
    return round(wer, 2), round(cer, 2)


# ─────────────────────────────────────────────────────────────────────────────
#  Per-group WER breakdown
# ─────────────────────────────────────────────────────────────────────────────

def group_wer(preds, refs, group_labels, group_name):
    """Break down WER by a categorical column (domain, mixing_type, etc.)"""
    groups = defaultdict(lambda: {"preds": [], "refs": []})
    for p, r, g in zip(preds, refs, group_labels):
        groups[g]["preds"].append(p)
        groups[g]["refs"].append(r)

    results = {}
    for g, data in sorted(groups.items()):
        if len(data["refs"]) == 0:
            continue
        try:
            wer = 100 * wer_metric.compute(
                predictions=data["preds"], references=data["refs"]
            )
        except Exception:
            wer = -1.0
        results[g] = {"wer": round(wer, 2), "n_samples": len(data["refs"])}
        log.info(f"    {group_name}={g:<25}: WER={wer:.2f}%  (n={len(data['refs'])})")
    return results


# ─────────────────────────────────────────────────────────────────────────────
#  Main evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(args: argparse.Namespace):
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # ── Load model ────────────────────────────────────────────────────────
    log.info(f"Loading model from: {args.model_dir}")
    processor = WhisperProcessor.from_pretrained(args.model_dir)
    model     = WhisperForConditionalGeneration.from_pretrained(args.model_dir).to(device)

    # ── Load dataset ──────────────────────────────────────────────────────
    log.info(f"Loading dataset from: {args.processed_data_dir}")
    dataset = load_from_disk(args.processed_data_dir)
    split   = dataset[args.split]
    log.info(f"  Evaluating split: {args.split}  ({len(split)} samples)")

    # ── Run inference ─────────────────────────────────────────────────────
    log.info("Running inference …")
    preds, refs = run_inference_on_dataset(
        model, processor, split, device, batch_size=args.batch_size
    )

    # ── Overall WER / CER ─────────────────────────────────────────────────
    log.info("Computing metrics …")
    overall_wer, overall_cer = compute_wer_cer(preds, refs)
    log.info(f"  Overall WER : {overall_wer:.2f}%")
    log.info(f"  Overall CER : {overall_cer:.2f}%")

    # ── Per-domain WER ────────────────────────────────────────────────────
    log.info("  Per-domain WER:")
    domain_wer = group_wer(preds, refs, split["domain"], "domain")

    # ── Per-mixing-type WER ───────────────────────────────────────────────
    log.info("  Per-mixing-type WER:")
    mixing_wer = group_wer(preds, refs, split["mixing_type"], "mixing_type")

    # ── Export per-sample results to CSV ──────────────────────────────────
    df = pd.DataFrame({
        "sample_id":    split["sample_id"],
        "reference":    refs,
        "prediction":   preds,
        "domain":       split["domain"],
        "mixing_type":  split["mixing_type"],
    })
    df["is_exact_match"] = df["reference"] == df["prediction"]

    # Compute per-row WER
    def row_wer(row):
        try:
            return round(100 * wer_metric.compute(
                predictions=[row["prediction"]], references=[row["reference"]]
            ), 2)
        except Exception:
            return -1.0

    df["sample_wer"] = df.apply(row_wer, axis=1)

    csv_path = os.path.join(args.output_dir, f"{args.split}_predictions.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8")
    log.info(f"  Predictions saved to: {csv_path}")

    # ── Show worst predictions ────────────────────────────────────────────
    log.info("\n  Worst 5 predictions (highest WER):")
    worst = df.nlargest(5, "sample_wer")[["reference", "prediction", "sample_wer"]]
    for _, row in worst.iterrows():
        log.info(f"    REF  : {row['reference']}")
        log.info(f"    PRED : {row['prediction']}")
        log.info(f"    WER  : {row['sample_wer']:.1f}%")
        log.info("    ─────")

    log.info("\n  Best 5 predictions (lowest WER):")
    best = df[df["sample_wer"] >= 0].nsmallest(5, "sample_wer")[
        ["reference", "prediction", "sample_wer"]
    ]
    for _, row in best.iterrows():
        log.info(f"    REF  : {row['reference']}")
        log.info(f"    PRED : {row['prediction']}")
        log.info(f"    WER  : {row['sample_wer']:.1f}%")
        log.info("    ─────")

    # ── Save summary JSON ─────────────────────────────────────────────────
    summary = {
        "model_dir":     args.model_dir,
        "split":         args.split,
        "n_samples":     len(split),
        "overall_wer":   overall_wer,
        "overall_cer":   overall_cer,
        "exact_match_pct": round(100 * df["is_exact_match"].mean(), 2),
        "domain_wer":    domain_wer,
        "mixing_type_wer": mixing_wer,
    }
    summary_path = os.path.join(args.output_dir, f"{args.split}_eval_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    log.info(f"\n  Summary saved to: {summary_path}")
    log.info("")
    log.info("━" * 50)
    log.info(f"  FINAL WER : {overall_wer:.2f}%")
    log.info(f"  FINAL CER : {overall_cer:.2f}%")
    log.info(f"  Exact Match: {summary['exact_match_pct']:.2f}%")
    log.info("━" * 50)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Evaluate Whisper model on test split",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--model_dir",           default="./whisper_finetuned")
    p.add_argument("--processed_data_dir",  default="./whisper_data")
    p.add_argument("--split",               default="test",
                   choices=["train", "validation", "test"])
    p.add_argument("--output_dir",          default="./eval_results")
    p.add_argument("--batch_size",          type=int, default=8)
    evaluate_model(p.parse_args())

#!/usr/bin/env python3
"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  STEP 2 — Fine-Tune Whisper on Telugu-English Code-Switch Data
  ──────────────────────────────────────────────────────────────
  Model  : openai/whisper-small  (recommended for this dataset size)
  Task   : ASR — audio → code-switched text
  Trainer: HuggingFace Seq2SeqTrainer (handles all the boilerplate)

  GPU memory guide:
    whisper-tiny   → 2 GB  VRAM  (fast, lower accuracy)
    whisper-small  → 5 GB  VRAM  (best accuracy/speed trade-off ← use this)
    whisper-medium → 10 GB VRAM  (best accuracy, needs good GPU)

  Run:
    python 02_train_whisper.py \
        --processed_data_dir ./whisper_data \
        --model_name openai/whisper-small \
        --output_dir ./whisper_finetuned \
        --num_train_epochs 10 \
        --per_device_train_batch_size 8

  On CPU only (slow but works for testing):
    python 02_train_whisper.py --no_fp16 --per_device_train_batch_size 2
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os
import argparse
import logging
from dataclasses import dataclass
from typing import Any

import torch
import numpy as np
from datasets import load_from_disk
from transformers import (
    WhisperForConditionalGeneration,
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)
import evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  DATA COLLATOR
#  Whisper needs variable-length label sequences zero-padded to the same length
#  within each batch.  This collator handles that padding correctly.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Pads input_features to fixed size (always [80, 3000] for Whisper)
    and pads labels while replacing the padding token id with -100
    so the loss function ignores those positions.
    """
    processor: WhisperProcessor

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        # ── input_features are already fixed-size [80, 3000] from prepare step
        input_features = [
            {"input_features": f["input_features"]} for f in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # ── Pad labels to same length within batch
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )

        # Replace padding with -100 to ignore in loss computation
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove the BOS token that Whisper prepends during generation
        # (it is already supplied by forced_decoder_ids during training)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


# ─────────────────────────────────────────────────────────────────────────────
#  WER METRIC  (Word Error Rate — the standard ASR evaluation metric)
# ─────────────────────────────────────────────────────────────────────────────

def make_compute_metrics(processor: WhisperProcessor):
    """
    Returns a compute_metrics function for Seq2SeqTrainer.
    WER = (Substitutions + Deletions + Insertions) / Reference words
    Lower is better.  Perfect = 0.  Typical Whisper fine-tune: 15-35%.
    """
    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids   = pred.predictions
        label_ids  = pred.label_ids

        # Replace -100 back with pad token so we can decode
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        # Decode predictions and references
        pred_str  = processor.tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        # Clean up whitespace
        pred_str  = [p.strip() for p in pred_str]
        label_str = [l.strip() for l in label_str]

        wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    return compute_metrics


# ─────────────────────────────────────────────────────────────────────────────
#  TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train(args: argparse.Namespace):
    # ── Load processed dataset ─────────────────────────────────────────────
    log.info(f"Loading processed dataset from: {args.processed_data_dir}")
    dataset = load_from_disk(args.processed_data_dir)
    log.info(f"Dataset:\n{dataset}")

    # ── Load Whisper model and processor ──────────────────────────────────
    log.info(f"Loading model: {args.model_name}")

    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.model_name)
    tokenizer = WhisperTokenizer.from_pretrained(
        args.model_name,
        language=args.language,
        task="transcribe"
    )
    processor = WhisperProcessor.from_pretrained(
        args.model_name,
        language=args.language,
        task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained(args.model_name)

    # ── Whisper configuration for fine-tuning ─────────────────────────────
    # Tell Whisper to ALWAYS output in our target language (not auto-detect)
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=args.language, task="transcribe"
    )
    # Suppress special tokens we don't want in output
    model.config.suppress_tokens = []

    # If we want the model to predict timestamps too (optional)
    # model.config.use_cache = False   # needed when gradient_checkpointing=True

    log.info(f"Model parameters: {model.num_parameters() / 1e6:.1f} M")

    # ── Data collator ─────────────────────────────────────────────────────
    collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    # ── Training arguments ────────────────────────────────────────────────
    use_fp16 = args.fp16 and torch.cuda.is_available()
    log.info(f"Training on: {'GPU (fp16)' if use_fp16 else 'CPU (fp32)'}")

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,

        # ── Epochs and batching ─────────────────────────────────────────
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,

        # ── Evaluation ──────────────────────────────────────────────────
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,     # lower WER is better

        # ── Generation settings (used during eval) ──────────────────────
        predict_with_generate=True,
        generation_max_length=225,   # Whisper's max output length

        # ── Optimiser ───────────────────────────────────────────────────
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.98,
        adam_epsilon=1e-6,

        # ── Mixed precision ─────────────────────────────────────────────
        fp16=use_fp16,

        # ── Logging ─────────────────────────────────────────────────────
        logging_steps=25,
        logging_dir=os.path.join(args.output_dir, "logs"),
        report_to=["tensorboard"],

        # ── Misc ─────────────────────────────────────────────────────────
        save_total_limit=3,          # keep only 3 best checkpoints
        push_to_hub=False,
        dataloader_num_workers=0,    # set >0 only on Linux with enough RAM
    )

    # ── Trainer ───────────────────────────────────────────────────────────
    compute_metrics = make_compute_metrics(processor)

    callbacks = []
    if args.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)
        )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation", dataset.get("test")),
        data_collator=collator,
        compute_metrics=compute_metrics,
        tokenizer=processor.feature_extractor,
        callbacks=callbacks,
    )

    # ── Train ─────────────────────────────────────────────────────────────
    log.info("Starting training …")
    log.info(f"  Epochs           : {args.num_train_epochs}")
    log.info(f"  Batch size       : {args.per_device_train_batch_size}")
    log.info(f"  Gradient accum   : {args.gradient_accumulation_steps}")
    log.info(f"  Effective batch  : "
             f"{args.per_device_train_batch_size * args.gradient_accumulation_steps}")
    log.info(f"  Learning rate    : {args.learning_rate}")
    log.info(f"  Output dir       : {args.output_dir}")

    train_result = trainer.train()

    # ── Save final model ──────────────────────────────────────────────────
    log.info("Saving final model …")
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    log.info("")
    log.info("Training complete.")
    log.info(f"  Model saved to: {args.output_dir}")
    log.info("")
    log.info("Next steps:")
    log.info("  python 03_evaluate.py --model_dir ./whisper_finetuned \\")
    log.info("      --processed_data_dir ./whisper_data")
    log.info("  python 04_inference.py --model_dir ./whisper_finetuned \\")
    log.info("      --audio_path ./your_audio.wav")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Fine-tune Whisper on Telugu-English code-switching dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--processed_data_dir", default="./whisper_data")
    p.add_argument("--model_name",         default="openai/whisper-small")
    p.add_argument("--output_dir",         default="./whisper_finetuned")
    p.add_argument("--language",           default="te",
                   help="Language code: 'te' for Telugu (code-switch model)")
    p.add_argument("--num_train_epochs",           type=int,   default=10)
    p.add_argument("--per_device_train_batch_size",type=int,   default=8)
    p.add_argument("--per_device_eval_batch_size", type=int,   default=8)
    p.add_argument("--gradient_accumulation_steps",type=int,   default=2)
    p.add_argument("--learning_rate",              type=float, default=1e-5)
    p.add_argument("--warmup_steps",               type=int,   default=200)
    p.add_argument("--early_stopping_patience",    type=int,   default=3,
                   help="Stop if WER does not improve for N evals. 0=disabled")
    p.add_argument("--fp16",    action="store_true", default=True,
                   help="Use mixed precision (GPU only)")
    p.add_argument("--no_fp16", dest="fp16", action="store_false")
    train(p.parse_args())

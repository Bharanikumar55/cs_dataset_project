# Telugu-English Code-Switching ASR Pipeline
## Whisper Fine-Tuning — Complete Workflow Guide

---

## Project Structure

```
telugu_english_asr/
│
├── te_en_dataset_v2/          ← Your existing dataset (from generate_dataset_v2.py)
│   ├── audio/original/        ← 5000 WAV files
│   ├── audio/augmented/       ← 50 000 augmented WAV files
│   ├── splits/
│   │   ├── train.jsonl        ← 3500 samples
│   │   ├── validation.jsonl   ← 750 samples
│   │   └── test.jsonl         ← 750 samples
│   └── metadata/
│
├── 01_prepare_dataset.py      ← Convert JSONL → HuggingFace DatasetDict
├── 02_train_whisper.py        ← Fine-tune Whisper
├── 03_evaluate.py             ← WER / CER evaluation
├── 04_inference.py            ← Transcribe new audio + Telugu script output
├── requirements_training.txt
└── README.md                  ← This file
```

---

## Step 0 — Install dependencies

```bash
# 1. Install PyTorch with GPU support (CUDA 12.1 example)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. Install everything else
pip install -r requirements_training.txt

# 3. Verify GPU is detected
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If you only have CPU (slow but works for testing):
```bash
pip install torch torchaudio
pip install -r requirements_training.txt
```

---

## Step 1 — Prepare Dataset

Converts your existing JSONL splits into HuggingFace arrow format with
log-mel features pre-extracted. This only needs to run once.

```bash
python 01_prepare_dataset.py \
    --dataset_dir  ./te_en_dataset_v2 \
    --output_dir   ./whisper_data \
    --model_name   openai/whisper-small \
    --language     te
```

**What it does:**
- Reads `splits/train.jsonl`, `validation.jsonl`, `test.jsonl`
- Loads each WAV file, resamples to 16 kHz
- Extracts log-mel spectrograms (shape: [80, 3000])
- Tokenises transcripts with Whisper tokenizer
- Saves processed dataset to `./whisper_data/` (arrow format)

**Expected output:**
```
DatasetDict({
    train:      Dataset({ features: [...], num_rows: 3500 })
    validation: Dataset({ features: [...], num_rows: 750  })
    test:       Dataset({ features: [...], num_rows: 750  })
})
```

**Time estimate:** ~10–15 minutes for 5000 samples on a normal laptop.

---

## Step 2 — Fine-Tune Whisper

```bash
# Recommended: whisper-small on GPU
python 02_train_whisper.py \
    --processed_data_dir ./whisper_data \
    --model_name         openai/whisper-small \
    --output_dir         ./whisper_finetuned \
    --num_train_epochs   10 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --learning_rate      1e-5

# On CPU only (use tiny model, small batch)
python 02_train_whisper.py \
    --model_name openai/whisper-tiny \
    --per_device_train_batch_size 2 \
    --no_fp16
```

### Which Whisper model to choose?

| Model          | Parameters | VRAM  | Speed    | WER (expected) |
|----------------|-----------|-------|----------|----------------|
| whisper-tiny   | 39 M      | 1 GB  | Fastest  | ~35-45%        |
| whisper-base   | 74 M      | 2 GB  | Fast     | ~25-35%        |
| whisper-small  | 244 M     | 5 GB  | Moderate | ~15-25% ← USE THIS |
| whisper-medium | 769 M     | 10 GB | Slow     | ~10-18%        |

### Monitor training

```bash
# In a separate terminal
tensorboard --logdir ./whisper_finetuned/logs
# Open: http://localhost:6006
```

Watch for:
- `eval/wer` should decrease every epoch
- If WER stops improving for 3 epochs → early stopping triggers automatically
- Training loss should decrease smoothly

### Expected training time

| GPU           | whisper-small | 10 epochs | 3500 samples |
|---------------|---------------|-----------|--------------|
| RTX 3060      | ~2-3 hours    |           |              |
| RTX 3090      | ~45 min       |           |              |
| T4 (Colab)    | ~2-3 hours    |           |              |
| CPU only      | ~20-30 hours  |           |              |

**Google Colab tip:** Use the free T4 GPU. Upload your `whisper_data/` folder
to Google Drive and mount it in Colab.

---

## Step 3 — Evaluate

```bash
python 03_evaluate.py \
    --model_dir          ./whisper_finetuned \
    --processed_data_dir ./whisper_data \
    --split              test \
    --output_dir         ./eval_results
```

**Output files:**
- `eval_results/test_predictions.csv` — every sample with ref, pred, WER
- `eval_results/test_eval_summary.json` — overall + per-domain WER

**How to read WER:**

```
WER = (Substitutions + Deletions + Insertions) / Total reference words × 100

WER = 0%    → Perfect transcription (impossible in practice)
WER < 20%   → Excellent for code-switching (publish-worthy)
WER 20-35%  → Good for synthetic TTS data
WER 35-50%  → Acceptable baseline, room for improvement
WER > 50%   → Model needs more data or different approach
```

---

## Step 4 — Inference

### Single audio file
```bash
python 04_inference.py \
    --audio      ./te_en_dataset_v2/audio/original/sample_00001.wav \
    --model_dir  ./whisper_finetuned
```

**Example output:**
```
TRANSCRIPTION RESULT
════════════════════════════════════════════════════════════
  File         : sample_00001.wav
  Duration     : 2.4 s
  Raw (Roman)  : nenu office ki velthunna meeting undi
  Mixed Script : నేను office కి వెళ్తున్న meeting ఉంది
  Word tags    :
    [TE] nenu
    [EN] office
    [TE] ki
    [TE] velthunna
    [EN] meeting
    [TE] undi
════════════════════════════════════════════════════════════
```

### Batch folder
```bash
python 04_inference.py \
    --audio_dir  ./te_en_dataset_v2/audio/original \
    --model_dir  ./whisper_finetuned \
    --output_csv ./batch_transcriptions.csv
```

### Evaluate on test JSONL (with WER)
```bash
python 04_inference.py \
    --from_jsonl ./te_en_dataset_v2/splits/test.jsonl \
    --model_dir  ./whisper_finetuned \
    --output_csv ./test_transcriptions.csv
```

---

## How to improve accuracy

### 1. Use augmented audio in training (biggest single improvement)

Your augmented audio is in `audio/augmented/`. Create an augmented JSONL:

```python
import pandas as pd, json, os

meta = pd.read_csv("./te_en_dataset_v2/metadata/metadata.csv")
rows = []
for _, r in meta.iterrows():
    # Add augmented paths with same text label
    for aug_path in eval(r["augmented_paths"]):  # list stored as string
        if os.path.exists(aug_path):
            rows.append({"audio": aug_path, "text": r["text"],
                         "sample_id": r["sample_id"] + "_aug",
                         "domain": r["domain"], "mixing_type": r["mixing_type"]})

# Save as augmented train JSONL
with open("./te_en_dataset_v2/splits/train_augmented.jsonl", "w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")
print(f"Augmented training samples: {len(rows)}")
# This gives you ~35,000 training samples instead of 3,500 → big WER improvement
```

Then re-run prepare with augmented data included.

### 2. Increase epochs gradually

Start with 10 epochs. If WER is still improving, run for 20-30 epochs.
Use `--early_stopping_patience 5` to prevent overfitting.

### 3. Learning rate schedule

- Start: 1e-5 (safe default)
- If training is unstable: try 5e-6
- If model converges too slowly: try 3e-5

### 4. Use whisper-medium for best results

If you have a GPU with 10+ GB VRAM:
```bash
python 02_train_whisper.py --model_name openai/whisper-medium
```

### 5. Add real recorded audio

Even 50-100 real human recordings mixed into training dramatically improves
real-world WER. Record yourself speaking the sentences and add to dataset.

---

## Resume Tips — How to describe this project

### One-liner:
> Fine-tuned OpenAI Whisper for Telugu-English code-switching ASR on a
> synthetic 5,000-sample dataset with 50,000 augmented variants.
> Achieved [your WER]% WER on the held-out test set.

### Bullet points:
- Built end-to-end ASR pipeline: data generation → TTS synthesis → Whisper fine-tuning → evaluation
- Applied 10 audio augmentation strategies (speed, pitch, noise, volume) per sample
- Implemented word-level language ID and Telugu Unicode transliteration post-processing
- Evaluated using WER and CER with per-domain and per-mixing-type breakdown
- Dataset structured as HuggingFace DatasetDict with JSONL manifests for reproducibility

### Research abstract (for college report):
> We present a Telugu-English code-switching automatic speech recognition system
> built on a synthetically generated dataset of 5,000 utterances covering 8
> semantic domains and 4 code-switching patterns. Audio was synthesised using
> Google Text-to-Speech and augmented with 10 variants per sample. We fine-tune
> OpenAI Whisper-small using HuggingFace Seq2SeqTrainer and evaluate on a
> held-out test split of 750 samples. Post-processing applies word-level language
> identification and rule-based transliteration of Telugu words to Unicode script.

---

## Checklist

After completing the pipeline:

- [ ] Step 0: GPU detected (`torch.cuda.is_available()` returns True)
- [ ] Step 1: `whisper_data/` folder created with train/validation/test splits
- [ ] Step 2: Training runs without CUDA OOM errors
- [ ] Step 2: `eval/wer` decreases over epochs in TensorBoard
- [ ] Step 2: Best model checkpoint saved to `whisper_finetuned/`
- [ ] Step 3: `test_eval_summary.json` shows WER < 40% (good for synthetic data)
- [ ] Step 4: Single file inference produces mixed-script output correctly
- [ ] (Optional) Include augmented audio in training set
- [ ] (Optional) Upload model to HuggingFace Hub for public demo

# 🎙️ Telugu-English Code-Switching Speech Recognition System

## 🚀 Project Overview

This project builds a complete end-to-end pipeline for generating, processing, and training a speech recognition model for **Telugu-English code-switched speech**.

Code-switching is common in real-world conversations (e.g., *"nenu office ki velthunna"*), but most speech recognition systems fail to handle such mixed-language inputs effectively.

This project solves that by:

* Generating a large-scale synthetic dataset
* Augmenting audio for robustness
* Preparing data for model training (Whisper)
* Building a foundation for accurate bilingual transcription

---

## 🎯 Key Features

* ✅ Telugu-English mixed sentence generation
* 🔊 Text-to-Speech (TTS) audio creation
* 🎛️ Audio augmentation (speed, pitch, noise, volume)
* 📊 Structured dataset with metadata
* 🧠 Data preprocessing for Whisper model training
* ⚙️ Scalable pipeline with resume support
* 🐞 Real-world debugging and optimization

---

## 🏗️ Project Pipeline

### 1️⃣ Sentence Generation

* Created natural Telugu-English mixed sentences
* Used templates + extended corpus (~700+ sentences)

### 2️⃣ Audio Generation (TTS)

* Converted text → speech using TTS models
* Generated `.wav` audio files for each sentence

### 3️⃣ Data Augmentation

Each audio sample was expanded into multiple variations:

* Speed (fast / slow)
* Pitch (up / down)
* Noise (low / medium)
* Volume adjustments

📈 Result:

> 1 sample → ~10 variations

---

### 4️⃣ Dataset Creation

| Component         | Count   |
| ----------------- | ------- |
| Original Samples  | 5,000   |
| Augmented Samples | ~50,000 |
| Total Samples     | ~55,000 |

Dataset split:

* 🟢 Train: 3,500 → expanded to ~35,000+
* 🔵 Validation: 750
* 🔴 Test: 750

---

### 5️⃣ Metadata

Each sample includes:

* Transcription (code-switched text)
* Audio file path
* Mixing type (Telugu dominant / English dominant / Balanced)
* Domain (daily life, education, technology, etc.)
* Duration

---

### 6️⃣ Data Preparation (Whisper)

Audio is transformed into model-ready format:

* 🎧 Audio → log-mel spectrograms
* 📝 Text → tokenized sequences

Output:
```
whisper_data/
├── train/
├── validation/
├── test/
```

---

## 🛠️ Tech Stack

* Python 🐍
* Librosa (audio processing)
* Pydub (audio conversion)
* gTTS / Edge-TTS (speech generation)
* HuggingFace Transformers 🤗
* Whisper Model (openai/whisper-small)
* Pandas, NumPy

---

## 📁 Project Structure

```
cs_dataset_project/
│
├── dataset_5k/              # Generated dataset (not uploaded)
├── whisper_training/        # Model training pipeline
│   ├── 01_prepare_dataset.py
│   ├── 02_train_whisper.py
│   ├── 03_evaluate.py
│   ├── 04_inference.py
│
├── generate_dataset_v2.py
├── sentences_corpus.py
├── create_augmented_jsonl.py
```

---

## ⚠️ Challenges & Solutions

### ❌ Problem:

Audio files not loading during preprocessing

### ✅ Solution:

* Fixed incorrect file paths
* Converted Windows backslashes (`\`) → forward slashes (`/`)
* Used absolute/relative path corrections

---

### ❌ Problem:

Out-of-Memory (OOM) crash during processing

### ✅ Solution:

* Leveraged resume-safe pipeline
* Restarted without data loss
* Optimized resource usage

---

## 📈 Current Status

* ✅ Dataset generation completed
* ✅ Augmentation applied (~55k samples)
* ✅ Data preprocessing pipeline running
* 🔄 Model training (next step)

---

## 🔮 Future Work

* Train Whisper model on dataset
* Improve transcription accuracy
* Add Telugu script conversion (transliteration)
* Deploy as real-time transcription system
* Optimize for low-resource environments

---

## 💡 Key Learnings

* Handling real-world multilingual data is complex
* Data preprocessing is as important as model training
* Debugging pipelines is a major part of ML engineering
* Dataset quality directly impacts model performance

---

## 🤝 Contributions

Open to improvements, suggestions, and collaborations!

---

## ⭐ Acknowledgements

* OpenAI Whisper
* HuggingFace Transformers
* Open-source audio processing tools

---

## 📌 Author

**Bharani Kumar**

---

🔥 *This project demonstrates building a real-world AI pipeline from scratch — from data generation to model training.*

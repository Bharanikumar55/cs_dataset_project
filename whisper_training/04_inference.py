#!/usr/bin/env python3
"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  STEP 4 — Inference + Post-Processing Pipeline
  ──────────────────────────────────────────────
  What this script does end-to-end:
    1. Load a fine-tuned Whisper model
    2. Accept any WAV / MP3 audio file
    3. Transcribe → raw code-switched Roman text
    4. Post-process word by word:
         • English words → kept in English
         • Telugu words  → converted to Telugu Unicode script
    5. Output both the raw Roman transcript and the mixed-script output

  Usage (single file):
    python 04_inference.py --audio path/to/audio.wav

  Usage (batch — folder of WAV files):
    python 04_inference.py --audio_dir ./audio/original \
        --output_csv ./transcriptions.csv

  Usage (run on test set and save results):
    python 04_inference.py --from_jsonl ./te_en_dataset_v2/splits/test.jsonl \
        --output_csv ./test_transcriptions.csv
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os
import re
import json
import glob
import argparse
import logging

import torch
import numpy as np
import librosa
import pandas as pd
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

TARGET_SR = 16_000


# ═════════════════════════════════════════════════════════════════════════════
#  TELUGU TRANSLITERATION ENGINE
#  Converts Roman-script Telugu words → Telugu Unicode script (అ, ఆ, ...)
#  Uses a rule-based approach with a phoneme lookup table.
#  This handles the most common Telugu phoneme patterns from our corpus.
# ═════════════════════════════════════════════════════════════════════════════

# ── Telugu Unicode phoneme map ────────────────────────────────────────────
# Order matters: longer patterns must come before shorter ones to avoid
# partial matches.  E.g. 'shu' must be checked before 'sh' and 's'.

TELUGU_VOWELS_MAP = [
    # Long vowels (must check before short ones)
    ("aa",  "ా"),   ("ee",  "ీ"),   ("oo",  "ూ"),
    ("ai",  "ై"),   ("au",  "ౌ"),   ("ou",  "ౌ"),
    ("ii",  "ీ"),   ("uu",  "ూ"),
    # Short vowels
    ("a",   "అ"),   ("i",   "ి"),   ("u",   "ు"),
    ("e",   "ె"),   ("o",   "ొ"),
]

TELUGU_CONSONANTS_MAP = [
    # Aspirated / compound consonants first
    ("kha",  "ఖ"), ("gha",  "ఘ"), ("cha",  "చ"), ("chha", "చ్ఛ"),
    ("jha",  "ఝ"), ("tha",  "థ"), ("dha",  "ధ"), ("pha",  "ఫ"),
    ("bha",  "భ"), ("sha",  "శ"), ("shu",  "శు"), ("shi",  "శి"),
    ("shaa", "శా"), ("shr",  "శ్ర"),
    # Plain consonants
    ("k",   "క"), ("g",   "గ"), ("ch",  "చ"), ("j",   "జ"),
    ("t",   "ట"), ("d",   "డ"), ("n",   "న"), ("p",   "ప"),
    ("b",   "బ"), ("m",   "మ"), ("y",   "య"), ("r",   "ర"),
    ("l",   "ల"), ("v",   "వ"), ("s",   "స"), ("h",   "హ"),
    ("f",   "ఫ"), ("z",   "జ"), ("w",   "వ"),
    # Halant marker (consonant without vowel)
    ("tt",  "ట్ట"), ("dd",  "డ్డ"), ("nn",  "న్న"),
    ("ll",  "ల్ల"), ("rr",  "ర్ర"), ("mm",  "మ్మ"),
    ("pp",  "ప్ప"), ("bb",  "బ్బ"), ("ss",  "స్స"),
]

# Full word transliteration dictionary — common Telugu words in the corpus
# Using this lookup first is faster and more accurate than pure rule-based.
TELUGU_WORD_DICT: dict[str, str] = {
    # Pronouns
    "nenu":   "నేను",
    "naku":   "నాకు",
    "nee":    "నీ",
    "meeru":  "మీరు",
    "mee":    "మీ",
    "vadu":   "వాడు",
    "aame":   "ఆమె",
    "vaalllu":"వాళ్ళు",
    # Common verbs
    "veltunna":    "వెళ్తున్న",
    "velthunna":   "వెళ్తున్న",
    "chestunna":   "చేస్తున్న",
    "chestanu":    "చేస్తాను",
    "chesanu":     "చేశాను",
    "chesamu":     "చేశాము",
    "cheseyali":   "చేయాలి",
    "cheyyali":    "చేయాలి",
    "cheppu":      "చెప్పు",
    "cheppadu":    "చెప్పాడు",
    "cheppandi":   "చెప్పండి",
    "vinataledhu": "వినటం లేదు",
    "tiragataledhu":"తిరగటం లేదు",
    "untunna":     "ఉంటున్న",
    "unnanu":      "ఉన్నాను",
    "unnamu":      "ఉన్నాము",
    "untundi":     "ఉంటుంది",
    "avutundi":    "అవుతుంది",
    "ayyindi":     "అయింది",
    "ayyanu":      "అయ్యాను",
    "raledhu":     "రాలేదు",
    "ledhu":       "లేదు",
    "ledu":        "లేదు",
    "kaadu":       "కాదు",
    "kadu":        "కాదు",
    "dorikiindi":  "దొరికింది",
    "poyindi":     "పోయింది",
    "vachindi":    "వచ్చింది",
    "vacchadu":    "వచ్చాడు",
    "vacchai":     "వచ్చాయి",
    "ayyaru":      "అయ్యారు",
    # Common adverbs / particles
    "chala":   "చాలా",
    "ippudu":  "ఇప్పుడు",
    "ikkade":  "ఇక్కడ",
    "akkade":  "అక్కడ",
    "eppudu":  "ఎప్పుడు",
    "emiti":   "ఏమిటి",
    "enti":    "ఏంటి",
    "enduku":  "ఎందుకు",
    "emi":     "ఏమి",
    "ela":     "ఎలా",
    "ekkade":  "ఎక్కడ",
    "inka":    "ఇంకా",
    "kani":    "కానీ",
    "kuda":    "కూడా",
    "ante":    "అంటే",
    "ani":     "అని",
    "ga":      "గా",
    "ki":      "కి",
    "lo":      "లో",
    "tho":     "తో",
    "nunchi":  "నుంచి",
    "gurinchi":"గురించి",
    "kosam":   "కోసం",
    "valla":   "వల్ల",
    "kashtam": "కష్టం",
    "bagundi":  "బాగుంది",
    "manchidi": "మంచిది",
    "pedda":    "పెద్ద",
    "chinna":   "చిన్న",
    "baad":     "తర్వాత",
    "mundugane":"ముందుగానే",
    # Discourse markers
    "aiyo":    "అయ్యో",
    "arre":    "అరే",
    "yaar":    "యార్",
    "maccha":  "మచ్చా",
    "ra":      "రా",
    "da":      "డా",
    # Food / things
    "biryani": "బిర్యానీ",
    "dosa":    "దోశ",
    "idly":    "ఇడ్లీ",
    "upma":    "ఉప్మా",
}

# ── Telugu word detector ──────────────────────────────────────────────────
# These are words that appear ONLY in Telugu contexts (not English)
_TELUGU_ONLY_WORDS = set(TELUGU_WORD_DICT.keys())

# Common English function words — never transliterate these
_ENGLISH_STOPWORDS = {
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "they",
    "this", "that", "the", "a", "an", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "can", "shall",
    "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "up", "about", "into", "through", "not", "no", "yes",
    "so", "very", "just", "also", "even", "now", "then", "here", "there",
    "when", "where", "who", "what", "how", "why", "all", "some", "any",
    "ok", "okay", "please", "thanks", "sorry", "hello", "hi", "bye",
    # English words common in code-switch context
    "office", "meeting", "class", "college", "phone", "laptop", "exam",
    "project", "team", "work", "job", "food", "happy", "sad", "free",
    "busy", "ready", "online", "late", "early", "clear", "best", "good",
    "bad", "wait", "done", "start", "stop", "check", "help", "send",
    "call", "text", "mail", "home", "back", "next", "last", "new", "old",
    "big", "small", "long", "short", "fast", "slow", "easy", "hard",
    "tired", "excited", "confused", "serious", "honest", "random",
    "friend", "bro", "ra", "da",
}


def is_telugu_word(word: str) -> bool:
    """
    Decide whether a Roman-script word should be transliterated to Telugu.
    Returns True if the word is in our Telugu dictionary.
    """
    w = word.lower().strip(".,!?;:'\"()")
    if w in _ENGLISH_STOPWORDS:
        return False
    if w in _TELUGU_ONLY_WORDS:
        return True
    return False


def transliterate_word(word: str) -> str:
    """
    Convert a single Roman-Telugu word to Telugu Unicode script.
    Tries dictionary lookup first, then falls back to rule-based mapping.
    """
    clean = word.lower().strip(".,!?;:'\"()")
    punct = word[len(clean):]   # trailing punctuation to re-attach

    # Dictionary lookup (most accurate)
    if clean in TELUGU_WORD_DICT:
        return TELUGU_WORD_DICT[clean] + punct

    # Rule-based fallback (covers words not in dictionary)
    result = []
    i = 0
    text = clean
    while i < len(text):
        matched = False
        # Try consonants first (up to 4 chars)
        for pattern, unicode_char in TELUGU_CONSONANTS_MAP:
            if text[i:].startswith(pattern):
                result.append(unicode_char)
                i += len(pattern)
                matched = True
                break
        if not matched:
            # Try vowels
            for pattern, unicode_char in TELUGU_VOWELS_MAP:
                if text[i:].startswith(pattern):
                    result.append(unicode_char)
                    i += len(pattern)
                    matched = True
                    break
        if not matched:
            result.append(text[i])   # keep as-is if no match
            i += 1

    return "".join(result) + punct


def postprocess_transcript(roman_text: str) -> dict:
    """
    Word-by-word post-processing of a code-switched transcript.

    Returns a dict with:
        raw_roman      — original Whisper output (unchanged)
        mixed_script   — English words in English + Telugu words in Telugu script
        word_tags      — list of (word, lang) pairs: ('nenu', 'TE') / ('office', 'EN')
        telugu_words   — Telugu words found (Roman form)
        english_words  — English words kept as-is
    """
    words = roman_text.split()
    mixed_parts = []
    word_tags   = []
    telugu_words  = []
    english_words = []

    for word in words:
        clean = word.lower().strip(".,!?;:'\"()")
        if is_telugu_word(clean):
            transliterated = transliterate_word(word)
            mixed_parts.append(transliterated)
            word_tags.append((word, "TE"))
            telugu_words.append(word)
        else:
            mixed_parts.append(word)           # keep English as-is
            word_tags.append((word, "EN"))
            english_words.append(word)

    return {
        "raw_roman":     roman_text,
        "mixed_script":  " ".join(mixed_parts),
        "word_tags":     word_tags,
        "telugu_words":  telugu_words,
        "english_words": english_words,
    }


# ═════════════════════════════════════════════════════════════════════════════
#  WHISPER INFERENCE ENGINE
# ═════════════════════════════════════════════════════════════════════════════

class WhisperTranscriber:
    """
    Wrapper around a fine-tuned Whisper model for easy inference.
    """

    def __init__(self, model_dir: str, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        log.info(f"Loading model from {model_dir} on {self.device}")
        self.processor = WhisperProcessor.from_pretrained(model_dir)
        self.model     = WhisperForConditionalGeneration.from_pretrained(
            model_dir
        ).to(self.device)
        self.model.eval()

    def transcribe_array(self, audio: np.ndarray, sample_rate: int = TARGET_SR) -> str:
        """Transcribe a numpy audio array.  Returns raw Roman text."""
        # Resample if needed
        if sample_rate != TARGET_SR:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=TARGET_SR)

        # Extract log-mel features
        inputs = self.processor.feature_extractor(
            audio, sampling_rate=TARGET_SR, return_tensors="pt"
        )
        input_features = inputs.input_features.to(self.device)

        # Generate transcription
        with torch.no_grad():
            predicted_ids = self.model.generate(
                input_features,
                max_new_tokens=225,
                forced_decoder_ids=self.processor.get_decoder_prompt_ids(
                    language=None, task="transcribe"
                ),
            )

        return self.processor.tokenizer.batch_decode(
            predicted_ids, skip_special_tokens=True
        )[0].strip()

    def transcribe_file(self, audio_path: str) -> dict:
        """
        Transcribe a WAV or MP3 file.
        Returns full post-processed result dict.
        """
        audio, sr = librosa.load(audio_path, sr=TARGET_SR, mono=True)
        roman     = self.transcribe_array(audio, TARGET_SR)
        result    = postprocess_transcript(roman)
        result["audio_path"] = audio_path
        result["duration_sec"] = round(len(audio) / TARGET_SR, 2)
        return result

    def transcribe_batch(self, audio_paths: list[str]) -> list[dict]:
        """Transcribe a list of files with progress bar."""
        results = []
        for path in tqdm(audio_paths, desc="Transcribing"):
            try:
                results.append(self.transcribe_file(path))
            except Exception as e:
                log.warning(f"Failed on {path}: {e}")
                results.append({"audio_path": path, "error": str(e)})
        return results


# ═════════════════════════════════════════════════════════════════════════════
#  CLI — single file / batch folder / JSONL test set
# ═════════════════════════════════════════════════════════════════════════════

def main(args: argparse.Namespace):
    transcriber = WhisperTranscriber(args.model_dir)

    # ── Mode 1: Single audio file ─────────────────────────────────────────
    if args.audio:
        result = transcriber.transcribe_file(args.audio)
        print("\n" + "═" * 60)
        print("  TRANSCRIPTION RESULT")
        print("═" * 60)
        print(f"  File         : {result['audio_path']}")
        print(f"  Duration     : {result['duration_sec']} s")
        print(f"  Raw (Roman)  : {result['raw_roman']}")
        print(f"  Mixed Script : {result['mixed_script']}")
        print(f"  Word tags    :")
        for word, lang in result["word_tags"]:
            print(f"    [{lang}] {word}")
        print("═" * 60)
        return

    # ── Mode 2: Batch folder ─────────────────────────────────────────────
    if args.audio_dir:
        paths = sorted(
            glob.glob(os.path.join(args.audio_dir, "*.wav")) +
            glob.glob(os.path.join(args.audio_dir, "*.mp3"))
        )
        if not paths:
            log.error(f"No WAV/MP3 files found in {args.audio_dir}")
            return
        log.info(f"Found {len(paths)} audio files in {args.audio_dir}")
        results = transcriber.transcribe_batch(paths)
        df = pd.DataFrame([{
            "audio_path":   r.get("audio_path", ""),
            "raw_roman":    r.get("raw_roman", ""),
            "mixed_script": r.get("mixed_script", ""),
            "duration_sec": r.get("duration_sec", 0),
            "error":        r.get("error", ""),
        } for r in results])
        df.to_csv(args.output_csv, index=False, encoding="utf-8")
        log.info(f"Results saved to: {args.output_csv}")
        return

    # ── Mode 3: JSONL test set (with WER computation) ────────────────────
    if args.from_jsonl:
        with open(args.from_jsonl, encoding="utf-8") as f:
            records = [json.loads(l) for l in f if l.strip()]

        log.info(f"Transcribing {len(records)} samples from {args.from_jsonl}")
        rows = []
        for rec in tqdm(records):
            try:
                result = transcriber.transcribe_file(rec["audio"])
                rows.append({
                    "sample_id":    rec.get("sample_id", ""),
                    "reference":    rec.get("text", ""),
                    "raw_roman":    result["raw_roman"],
                    "mixed_script": result["mixed_script"],
                    "audio_path":   rec["audio"],
                    "domain":       rec.get("domain", ""),
                    "mixing_type":  rec.get("mixing_type", ""),
                })
            except Exception as e:
                log.warning(f"Error on {rec['audio']}: {e}")

        df = pd.DataFrame(rows)

        # Compute WER if evaluate is available
        try:
            import evaluate as ev
            wer_metric = ev.load("wer")
            wer = 100 * wer_metric.compute(
                predictions=df["raw_roman"].tolist(),
                references=df["reference"].tolist()
            )
            log.info(f"Overall WER: {wer:.2f}%")
            df["wer_pct"] = wer
        except Exception:
            log.warning("Could not compute WER (install 'evaluate' package)")

        df.to_csv(args.output_csv, index=False, encoding="utf-8")
        log.info(f"Results saved to: {args.output_csv}")

        # Print a few examples
        print("\nSample outputs:")
        for _, row in df.head(5).iterrows():
            print(f"  REF   : {row['reference']}")
            print(f"  ROMAN : {row['raw_roman']}")
            print(f"  MIXED : {row['mixed_script']}")
            print()


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Inference + Telugu-script post-processing pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # Three mutually exclusive input modes
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--audio",       help="Path to a single WAV or MP3 file")
    g.add_argument("--audio_dir",   help="Folder of WAV/MP3 files for batch inference")
    g.add_argument("--from_jsonl",  help="JSONL manifest (test split) for WER evaluation")

    p.add_argument("--model_dir",   default="./whisper_finetuned",
                   help="Path to fine-tuned Whisper model directory")
    p.add_argument("--output_csv",  default="./transcriptions.csv",
                   help="Output CSV path (for batch / JSONL modes)")
    main(p.parse_args())

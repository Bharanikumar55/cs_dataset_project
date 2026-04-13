import pandas as pd
import json
import os

BASE_DIR = os.path.abspath("dataset_5k")

df = pd.read_csv("dataset_5k/metadata/metadata.csv")

output_file = "dataset_5k/train_augmented.jsonl"

def fix_path(p):
    p = p.replace("\\", "/")  # fix slashes
    if "dataset_5k/" in p:
        p = p.split("dataset_5k/")[-1]
    full = os.path.join(BASE_DIR, p)
    return full.replace("\\", "/")  # FINAL fix

with open(output_file, "w", encoding="utf-8") as f:
    for _, row in df.iterrows():
        text = row["text"]

        # original
        audio_path = fix_path(row["audio_path_wav"])
        f.write(json.dumps({
            "audio": audio_path,
            "text": text
        }) + "\n")

        # augmented
        if pd.notna(row["augmented_paths"]):
            aug_list = eval(row["augmented_paths"])
            for aug in aug_list:
                aug_path = fix_path(aug)
                f.write(json.dumps({
                    "audio": aug_path,
                    "text": text
                }) + "\n")

print("✅ JSONL fixed with proper absolute paths + forward slashes")
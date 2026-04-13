import json

def fix_file(input_path):
    output_lines = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)

            # Fix path
            p = data["audio"].replace("\\", "/")
            if p.startswith("dataset_5k/"):
                p = p.replace("dataset_5k/", "../dataset_5k/")

            data["audio"] = p
            output_lines.append(json.dumps(data))

    # overwrite file
    with open(input_path, "w", encoding="utf-8") as f:
        for line in output_lines:
            f.write(line + "\n")

    print(f"✅ Fixed: {input_path}")


# FIX BOTH FILES
fix_file("dataset_5k/splits/validation.jsonl")
fix_file("dataset_5k/splits/test.jsonl")
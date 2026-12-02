import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_json(p):
    with open(p) as f:
        return json.load(f)


def load_jsonl(p):
    rows = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    agri = load_json(os.path.join(DATA_DIR, "agriqa_clean.json"))
    kv = load_json(os.path.join(DATA_DIR, "kisanvaani_clean.json"))
    img = load_jsonl(os.path.join(DATA_DIR, "crop_image_qa.jsonl"))

    text_pairs = agri + kv

    # estimate tokens: text (q+a) + image token estimate (fixed ~576 per 336x336 tile)
    wc = 0
    for p in text_pairs:
        wc += len(p["question"].split()) + len(p["answer"].split())
    text_tokens = wc * 1.3
    img_tokens = len(img) * 576  # rough vision-token cost per image

    summary = {
        "text_pairs": len(text_pairs),
        "image_pairs": len(img),
        "text_tokens_est": text_tokens,
        "image_tokens_est": img_tokens,
        "total_tokens_est": text_tokens + img_tokens,
    }
    print(json.dumps(summary, indent=2))
    with open(os.path.join(DATA_DIR, "dataset_summary.json"), "w") as f:
        json.dump(summary, f)
    print(f"\nTotal train+val+test ready. files under {DATA_DIR}")

    # write a combined manifest (text paths + image jsonl path) for the trainer to use
    manifest = {
        "text_files": ["agriqa_clean.json", "kisanvaani_clean.json"],
        "image_file": "crop_image_qa.jsonl",
    }
    with open(os.path.join(DATA_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f)


if __name__ == "__main__":
    main()
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from datasets import load_dataset

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def clean_text(s):
    if s is None:
        return ""
    if isinstance(s, (list, tuple)):
        s = s[0] if len(s) > 0 else ""
    s = str(s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def build_text_pairs(dsid, split, qk, ak, out_name):
    ds = load_dataset(dsid, split=split)
    df = ds.to_pandas()
    pairs = []
    dropped = 0
    for _, row in df.iterrows():
        q = clean_text(row[qk])
        a = clean_text(row[ak])
        if not q or not a or len(q) < 4 or len(a) < 4:
            dropped += 1
            continue
        pairs.append({"question": q, "answer": a})
    # dedupe by question
    seen = set()
    uniq = []
    for p in pairs:
        if p["question"] not in seen:
            seen.add(p["question"])
            uniq.append(p)
    out_path = os.path.join(DATA_DIR, out_name)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(uniq, f)
    print(f"{out_name}: {len(uniq)} pairs (dropped {dropped} invalid, {len(pairs)-len(uniq)} dups)")
    return uniq


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    # agriQA
    agri = build_text_pairs("shchoi83/agriQA", "train", "questions", "answers", "agriqa_clean.json")
    # KisanVaani (may only have test/train) - try train
    try:
        kv = build_text_pairs("KisanVaani/agriculture-qa-english-only", "train", "question", "answers", "kisanvaani_clean.json")
    except Exception as e:
        print("KisanVaani train failed, trying test:", str(e)[:60])
        kv = build_text_pairs("KisanVaani/agriculture-qa-english-only", "test", "question", "answers", "kisanvaani_clean.json")

    # estimate token count (rough: ~1.3 tokens/word)
    total_chars = 0
    for p in agri + kv:
        total_chars += len(p["question"]) + len(p["answer"])
    est_words = total_chars / 6  # approx 6 chars/word
    est_tokens = est_words * 1.3
    print(f"\nTotal cleaned pairs: {len(agri) + len(kv)}")
    print(f"Estimated tokens (q+a, ~1.3 tok/word): {est_tokens/1e6:.1f}M")


if __name__ == "__main__":
    main()
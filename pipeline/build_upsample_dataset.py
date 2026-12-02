"""Build a targeted upsampling file for the VLM's known-failing classes.

Mines the *verified* fix-pass dataset (final_dataset.jsonl) for high-quality
rows in the classes the curated eval keeps failing on, dedupes against the
eval set so we do not train on eval questions, and writes a small JSONL that
can be merged into the training set for a targeted LoRA run.

Why "verified": final_dataset.jsonl is the set that already went through the
fix pass, so the harmful answers (stake/lift/benomyl/Gros Michel/virus) were
already removed. We still apply a safety filter.

Usage: python pipeline/build_upsample_dataset.py
Writes: results/gen100k_final/upsample_dataset.jsonl
"""

from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL = os.path.join(ROOT, "results", "gen100k_final", "final_dataset.jsonl")
EVAL = os.path.join(ROOT, "results", "gen100k_final", "eval_curated.jsonl")
OUT = os.path.join(ROOT, "results", "gen100k_final", "upsample_dataset.jsonl")

# These are the exact failure classes + a cap per class so one class cannot
# dominate the 177k training set.
CLASS_RULES = {
    "nematode": {
        "keywords": ["root-knot", "root knot", "meloidogyne", "root galls", "galls"],
        "forbidden": ["virus", "alfalfa mosaic", "rhizoctonia", "pythium",
                      "imidacloprid", "corn smut", "smut", "herbicide"],
        "required": ["nematode", "galls", "meloidogyne"],
        "answer_require": ["nematode", "meloidogyne", "nematicide", "marigold",
                           "rotation", "resistant variety", "root-knot"],
        "cap": 300,
    },
    "fusarium": {
        "keywords": ["fusarium", "panama disease", "banana wilt"],
        "forbidden": ["benomyl", "gros michel", "cure", "treat with fungicide",
                      "imidacloprid"],
        "required": ["fusarium"],
        "answer_require": ["fusarium", "rotate", "remove", "destroy",
                           "resistant", "solarize"],
        "cap": 600,
    },
    "lodging": {
        "keywords": ["lodging", "lodged", "wind-flattened", "flattened", "gooseneck"],
        "forbidden": ["lift", "stake", "prop", "replant", "trellis", "stand up",
                      "straighten", "tamp"],
        "required": ["recover", "harvest", "lodg"],
        "answer_require": ["recover", "gooseneck", "harvest", "reduce nitrogen",
                           "lodging-resistant", "stiff-straw"],
        "cap": 1200,
    },
    "irrigation_decision": {
        "keywords": ["flower", "flowering", "silking", "tassel"],
        "question_require": ["water", "irrigat", "moisture", "drought", "rain"],
        "forbidden": [],
        "required": ["flower"],
        "crop_anchor": ["maize", "corn", "wheat", "cereal", "sorghum", "millet"],
        "cap": 4000,
    },
    "disease_id": {
        "keywords": ["northern corn leaf blight", "common rust", "gray leaf spot",
                     "exserohilum", "puccinia", "cercospora"],
        "forbidden": [],
        "required": [],
        "cap": 2000,
    },
}


def _load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _evalset():
    rows = _load_jsonl(EVAL)
    return {r["question"].strip().lower() for r in rows}


def main():
    all_rows = _load_jsonl(FINAL)
    eval_qs = _evalset()

    selected = {}
    for cls, rules in CLASS_RULES.items():
        got = []
        for r in all_rows:
            if len(got) >= rules["cap"]:
                break
            q = (r["question"] + " " + r["answer"]).lower()
            kws = rules["keywords"]
            forb = rules["forbidden"]
            reqs = rules["required"]
            if not any(k in q for k in kws):
                continue
            if any(f in q for f in forb):
                continue
            if reqs and not any(req in q for req in reqs):
                continue
            anchor = rules.get("crop_anchor")
            if anchor and not any(c in q for c in anchor):
                continue
            qreq = rules.get("question_require")
            if qreq and not any(k in r["question"].lower() for k in qreq):
                continue
            areq = rules.get("answer_require")
            if areq and not any(k in r["answer"].lower() for k in areq):
                continue
            # do not let an eval question leak into training
            if r["question"].strip().lower() in eval_qs:
                continue
            if len(r["answer"]) < 100:
                continue
            got.append(r)
        selected[cls] = got
        print(f"{cls:22} selected={len(got):5}")

    total = sum(len(v) for v in selected.values())
    with open(OUT, "w") as f:
        for cls, rows in selected.items():
            for r in rows:
                f.write(json.dumps({"question": r["question"], "answer": r["answer"],
                                    "upsample_class": cls}) + "\n")
    print(f"\nwrote {total} upsampled rows to {OUT}")


if __name__ == "__main__":
    main()
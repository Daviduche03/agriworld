"""Merge, dedupe and analyze the generated QA dataset.

Pulls gen100k_*.json and gen100k_b_*.json shards from the `agriworld-data`
Modal volume, dedupes (exact + near-duplicate), and writes:
  - a clean merged dataset JSONL to <out_dir>/clean_dataset.jsonl
  - a detailed quality report to <out_dir>/dataset_report.txt

Usage:
  python pipeline/analyze_dataset.py [--out-dir results/gen100k_final]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from datetime import datetime

import modal

VOL = modal.Volume.from_name("agriworld-data", create_if_missing=False)
SHARD_NAMES = [f"gen100k_{i}.json" for i in range(10)] + [f"gen100k_b_{i}.json" for i in range(10)]


def load_shards() -> list:
    rows = []
    per_shard = {}
    for name in SHARD_NAMES:
        raw = b"".join(VOL.read_file(name))
        items = json.loads(raw)
        per_shard[name] = len(items)
        rows.extend(items)
    return rows, per_shard


def norm_question(q: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", q.lower()).split())


def word_set(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def shingles(s: set, k: int = 5):
    words = sorted(s)
    return {" ".join(words[i:i + k]) for i in range(max(0, len(words) - k + 1))}


def dedupe(rows: list, jaccard_threshold: float = 0.85) -> tuple:
    """Exact dedup by normalized question, then near-dup via shingle buckets.
    Keeps the first-seen item from each cluster. Returns (kept, stats,
    removed_records)."""
    removed_records = []  # [{"row": {...}, "reason": str, "matched_row": {...} or None, "jaccard": float or None}]
    seen_exact: dict = {}
    kept = []
    dropped_exact = 0

    for row in rows:
        q = norm_question(str(row.get("question", "")))
        if not q:
            dropped_exact += 1
            removed_records.append({"row": row, "reason": "invalid/empty question", "matched_row": None, "jaccard": None})
            continue
        if q in seen_exact:
            dropped_exact += 1
            removed_records.append({"row": row, "reason": "exact_duplicate",
                                    "matched_row": kept[seen_exact[q]], "jaccard": 1.0})
            continue
        seen_exact[q] = len(kept)
        kept.append(row)

    # near-dup: bucket by 5-shingle of the question's word set.
    # Within each bucket, keep items that differ from every kept representative
    # (greedy, avoids full pairwise O(n^2)).
    buckets: dict = {}
    for k, row in enumerate(kept):
        ws = word_set(str(row.get("question", "")))
        for sh in shingles(ws):
            buckets.setdefault(sh, []).append(k)

    final = []
    dropped_near = 0
    kept_ws: dict = {}  # kept-index -> word set of the kept representative

    for k, row in enumerate(kept):
        ws = word_set(str(row.get("question", "")))
        # compare against already-kept items that share at least one bucket
        candidates = set()
        for sh in shingles(ws):
            candidates.update(buckets.get(sh, ()))
        dup = False
        dup_with = None
        dup_jaccard = None
        for j in candidates:
            rws = kept_ws.get(j)
            if rws is not None:
                sj = jaccard(ws, rws)
                if sj >= jaccard_threshold:
                    if dup_with is None or sj > dup_jaccard:
                        dup = True
                        dup_with = j
                        dup_jaccard = sj
        if dup:
            dropped_near += 1
            removed_records.append({"row": row, "reason": "near_duplicate",
                                    "matched_row": kept[dup_with], "jaccard": round(dup_jaccard, 3)})
            continue
        kept_ws[k] = ws
        final.append(row)

    stats = {"exact_dropped": dropped_exact, "near_dropped": dropped_near}
    return final, stats, removed_records


def topic_of(text: str) -> str:
    KEYWORDS = {
        "definitions": ["growing degree", "wilting point", "evapotranspiration",
                        "internode", "anthesis", "tassel", "vernali", "scarific",
                        "allelopathy", "cation exchange", "humus", "fertigation",
                        "salin", "dormancy", "hardpan", "loam", "gmo", "node and",
                        "meaning of", "term means", "what does gdd", "gdd meaning",
                        "does gdd", "gdp", "mean in", "adding corn", "booting stage",
                        "milk stage", "dent stage", "black layer"],
        "soil_moisture": ["soil moisture", "moisture level", "overwater", "underwater", "waterlog",
                          "field capacity", "squeeze test", "feel test", "saturated", "when to water"],
        "irrigation": ["irrigat", "drip", "sprinkler", "furrow", "deficit irrig",
                       "irrigation", "mm of water", "water deeply", "irrigate"],
        "soil_chem": ["ph", "lime", "sulfur", "sulphur", "nutrient availab", "zinc", "manganese",
                      "boron", "gypsum", "cec", "sodic", "salt-affect"],
        "disease_id": ["blight", "rust", "mildew", "anthracnose", "wilt", "blast", "mosaic",
                       "lesion", "pustule", "fung", "leaf spot", "disease"],
        "nutrition": ["nitrogen", "potassium", "phosphorus", "npk", "urea", "ssp", "mop",
                      "fertiliz", "foliar", "deficiency"],
        "pest_weed": ["fall armyworm", "stem borer", "aphid", "whitefly", "mealybug", "fruit fly",
                      "mite", "cutworm", "termite", "rodent", "insecticide", "weed", "ipm", "pest"],
        "crop_specific": ["maize", "corn", "tomato", "rice", "cassava", "groundnut", "pepper",
                          "spacing", "population", "blossom-end", "planting depth"],
        "climate": ["heat stress", "frost", "flood", "hail", "drought", "windbreak", "planting window",
                    "temperature", "weather", "climate"],
        "troubleshoot": ["germination", "stunted", "yellowing", "curling", "wilting", "white spot",
                         "purple leaf", "blossom drop", "fruit crack", "empty grain", "lodging",
                         "rotting", "not growing"],
        "economics": ["profitable", "profit", "cost", "price", "storage", "record keep",
                      "cooperative", "seed saving", "market", "sell"],
        "organic": ["neem", "garlic", "soap", "compost", "green manure", "biochar", "no-till",
                    "cover crop", "bone meal", "compost tea", "organic"],
    }
    t = text.lower()
    best = "other"
    best_score = 0
    for name, kws in KEYWORDS.items():
        score = sum(1 for k in kws if k in t)
        if score > best_score:
            best_score = score
            best = name
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/gen100k_final")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows, per_shard = load_shards()
    total = len(rows)
    print(f"loaded {total} rows from {len(per_shard)} shards")

    cleaned, stats, removed_records = dedupe(rows, args.threshold)

    os.makedirs(args.out_dir, exist_ok=True)
    clean_path = os.path.join(args.out_dir, "clean_dataset.jsonl")
    with open(clean_path, "w") as f:
        for row in cleaned:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # audit file: every removed row, why, and (for near-dupes) the kept twin
    removal_path = os.path.join(args.out_dir, "removed_dupes.jsonl")
    with open(removal_path, "w") as f:
        for rec in removed_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[written] {removal_path} ({len(removed_records)} removed rows)")

    # ---------------- statistics ----------------
    random.seed(args.seed)
    qlens = [len(str(r["question"])) for r in cleaned]
    alens = [len(str(r["answer"])) for r in cleaned]
    topics = Counter()
    for r in cleaned:
        topics[topic_of(f"{r['question']} {r['answer']}")] += 1

    qwords = [len(re.findall(r"[a-zA-Z0-9]+", str(r["question"]))) for r in cleaned]
    awords = [len(re.findall(r"[a-zA-Z0-9]+", str(r["answer"]))) for r in cleaned]

    def pct(x, n):
        return f"{100 * x / n:.1f}%"

    lines = []
    lines.append("=" * 72)
    lines.append("AGRIWORLD GENERATED QA DATASET — QUALITY REPORT")
    lines.append(f"generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("=" * 72)
    lines.append("")
    lines.append("1. VOLUME & SHARDS (before dedup)")
    lines.append("-" * 72)
    lines.append(f"  shard files analyzed: {len(per_shard)}")
    lines.append(f"  raw items loaded:     {total}")
    lines.append("  per-shard counts (raw):")
    for name, n in per_shard.items():
        lines.append(f"    {name}: {n}")
    lines.append("")
    lines.append("2. DEDUPLICATION")
    lines.append("-" * 72)
    lines.append(f"  exact duplicates removed: {stats['exact_dropped']} ({pct(stats['exact_dropped'], total)})")
    lines.append(f"  near-duplicates removed:  {stats['near_dropped']} ({pct(stats['near_dropped'], total)})")
    lines.append(f"  jaccard threshold:        {args.threshold}")
    lines.append(f"  TOTAL KEPT (clean):       {len(cleaned)} ({pct(len(cleaned), total)} of raw)")
    lines.append("")
    lines.append("3. STRUCTURAL VALIDITY (clean set)")
    lines.append("-" * 72)
    missing = sum(1 for r in cleaned if "question" not in r or "answer" not in r)
    empty_q = sum(1 for r in cleaned if not str(r.get("question", "")).strip())
    empty_a = sum(1 for r in cleaned if not str(r.get("answer", "")).strip())
    short_a = sum(1 for a in alens if a < 40)
    ai_boiler = sum(1 for r in cleaned if re.search(r"as an (ai|assistant)|language model|i cannot|i can't", f"{r['question']} {r['answer']}", re.I))
    lines.append(f"  rows missing question or answer keys: {missing}")
    lines.append(f"  empty questions: {empty_q}")
    lines.append(f"  empty answers:   {empty_a}")
    lines.append(f"  answers < 40 chars (likely useless): {short_a} ({pct(short_a, len(cleaned))})")
    lines.append(f"  AI-boilerplate text (should be 0): {ai_boiler}")
    lines.append("")
    lines.append("4. LENGTH DISTRIBUTIONS (clean set)")
    lines.append("-" * 72)
    lines.append(f"  questions: mean {sum(qlens) / len(qlens):.0f} chars, "
                 f"{sum(qwords) / len(qwords):.0f} words  |  range {min(qlens)}-{max(qlens)}")
    lines.append(f"  answers:   mean {sum(alens) / len(alens):.0f} chars, "
                 f"{sum(awords) / len(awords):.0f} words  |  range {min(alens)}-{max(alens)}")
    lines.append(f"  q < 20 chars: {sum(1 for q in qlens if q < 20)} | q > 250: {sum(1 for q in qlens if q > 250)}")
    lines.append(f"  a < 80 chars: {sum(1 for a in alens if a < 80)} | a > 600: {sum(1 for a in alens if a > 600)}")
    lines.append("")
    lines.append("5. TOPIC DISTRIBUTION (clean set, keyword classifier)")
    lines.append("-" * 72)
    for name, n in topics.most_common():
        lines.append(f"  {name:18s} {n:7d}  {pct(n, len(cleaned))}")
    lines.append("")
    lines.append("6. RANDOM SAMPLE (12 rows)")
    lines.append("-" * 72)
    for i, r in enumerate(random.sample(cleaned, min(12, len(cleaned)))):
        lines.append(f"  [{i + 1}] Q: {r['question']}")
        lines.append(f"      A: {str(r['answer'])[:220]}{'...' if len(str(r['answer'])) > 220 else ''}")
    lines.append("")

    report_path = os.path.join(args.out_dir, "dataset_report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\n[written] {clean_path} ({len(cleaned)} rows)")
    print(f"[written] {report_path}")


if __name__ == "__main__":
    main()

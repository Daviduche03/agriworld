import json
import os
import re
import sqlite3
import sys

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

JUNK_PATTERNS = [
    r"explain(ed)? in (de|great )?details?",
    r"forwarded to (the )?expert",
    r"asking about",
    r"query (is )?(regarding|about)",
    r"replied to the query",
    r"advice( him| her)? in details",
    r"^yes$", r"^no$", r"^ok$",
]


def is_junk(answer):
    a = answer.lower().strip()
    if len(a.split()) < 5:
        return True
    return any(re.search(p, a) for p in JUNK_PATTERNS)


def load_json(p):
    with open(p) as f:
        return json.load(f)


def main():
    # 1. Load cleaned agri + kisanvaani, filter junk deterministically
    agri = load_json(os.path.join(DATA_DIR, "agriqa_clean.json"))
    kv = load_json(os.path.join(DATA_DIR, "kisanvaani_clean.json"))
    keep_agri = [a for a in agri if not is_junk(a["answer"])]
    keep_kv = [a for a in kv if not is_junk(a["answer"])]
    print(f"agriqa: {len(agri)} -> {len(keep_agri)} after junk filter")
    print(f"kisanvaani: {len(kv)} -> {len(keep_kv)} after junk filter")

    # 2. Load the old db pairs (18k)
    db_path = "/Users/apple/Documents/code/python/datapipe/data/text/urls.db"
    con = sqlite3.connect(db_path)
    old_rows = con.execute("SELECT question, answer FROM structured_data").fetchall()
    old = [{"question": q, "answer": a} for q, a in old_rows if q and a and len(str(a).split()) >= 5]
    print(f"old db: {len(old_rows)} -> {len(old)} usable")

    # 3. Combine
    combined = keep_agri + keep_kv + old
    # dedupe by (question normalized)
    seen = set()
    uniq = []
    for p in combined:
        key = re.sub(r"[^a-z0-9 ]", "", p["question"].lower()).strip()
        if key and key not in seen:
            seen.add(key)
            uniq.append(p)
    print(f"combined: {len(combined)} -> {len(uniq)} after cross-dedup")

    # 4. Save the input for Goal-1 cleaning (will be sent to Modal)
    out = os.path.join(DATA_DIR, "goal1_input.json")
    with open(out, "w") as f:
        json.dump(uniq, f)
    print(f"saved {out} ({len(uniq)} pairs)")


if __name__ == "__main__":
    main()
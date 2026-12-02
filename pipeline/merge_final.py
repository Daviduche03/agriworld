import glob
import json
import os
import re
import sqlite3
import sys

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
PULL_DIR = os.path.join(DATA_DIR, "modal_pull")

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


def main():
    # 1. Synthetic pairs (all goal2 files)
    synthetic = []
    for f in glob.glob(os.path.join(PULL_DIR, "goal2_*.json")):
        d = json.load(open(f))
        for x in d:
            if x.get("answer") and len(x["answer"].split()) >= 5 and x.get("question"):
                synthetic.append({"question": x["question"], "answer": x["answer"]})
    print(f"synthetic (goal2): {len(synthetic)}")

    # 2. Old db pairs
    con = sqlite3.connect("/Users/apple/Documents/code/python/datapipe/data/text/urls.db")
    old = [{"question": q, "answer": a} for q, a in con.execute("SELECT question, answer FROM structured_data")]
    old = [o for o in old if o["answer"] and len(str(o["answer"]).split()) >= 5]
    print(f"old db: {len(old)}")

    # 3. Rule-filtered agri + kisanvaani
    agri = json.load(open(os.path.join(DATA_DIR, "agriqa_clean.json")))
    kv = json.load(open(os.path.join(DATA_DIR, "kisanvaani_clean.json")))
    rule = [{"question": a["question"], "answer": a["answer"]} for a in agri + kv if not is_junk(a["answer"])]
    print(f"rule-filtered agri+kv: {len(rule)}")

    # 4. Goal-1 AI-regenerated (non-error, non-short)
    goal1 = []
    for f in sorted(glob.glob(os.path.join(PULL_DIR, "goal1_clean_*.json"))):
        d = json.load(open(f))
        for x in d:
            if x.get("error"):
                continue
            a = x.get("answer", "")
            if not a or len(a.split()) < 5:
                continue
            goal1.append({"question": x["question"], "answer": a})
    print(f"goal1 regenerated: {len(goal1)}")

    combined = synthetic + old + rule + goal1
    seen = set()
    uniq = []
    for p in combined:
        key = re.sub(r"[^a-z0-9 ]", "", p["question"].lower()).strip()
        if key and key not in seen:
            seen.add(key)
            uniq.append(p)
    print(f"combined: {len(combined)} -> unique: {len(uniq)}")

    out = os.path.join(DATA_DIR, "final_dataset.json")
    with open(out, "w") as f:
        json.dump(uniq, f)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
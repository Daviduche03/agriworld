"""Fix pass for the AgriWorld clean QA dataset.

Detects rows containing the three confirmed error classes from the manual
verification audit (verification_report.md), regenerates correct answers via
the multi-provider pool, tops up thin topics (economics, troubleshoot), and
re-dedupes into a final dataset.

Error classes:
  class1  root galls / stunting misdiagnosed as a virus (real cause: root-knot
          nematode Meloidogyne)
  class2  banana Fusarium wilt: recommends Gros Michel (susceptible) or benomyl
          (ineffective) as control
  class3  wind/lodging in cereals: advises lifting, replanting, staking wheat
          (real management: let plants recover, adjust harvest)

Usage:
  modal run pipeline/fix_dataset_modal.py
"""

import json
import os
import random
import re

import modal

MOUNT = "/data"
DATA_VOL = modal.Volume.from_name("agriworld-data", create_if_missing=False)
IN_FILE = "fix_in/clean_dataset.jsonl"
OUT_FILE = "fix_out/final_dataset.jsonl"
LOG_FILE = "fix_out/fix_log.jsonl"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("requests")
    .add_local_file("pipeline/providers.py", remote_path="/root/providers.py")
)

app = modal.App("agriworld-fixpass")

AGRI_SECRETS = [
    modal.Secret.from_name("agri-keys"),
    modal.Secret.from_name("groq-keys-b"),
]

# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------

def classify(row):
    q = str(row.get("question", "")).lower()
    a = str(row.get("answer", "")).lower()
    if ("gall" in q or "gall" in a) and ("mosaic" in a or "virus" in a) and "root" in q:
        return "class1_nematode"
    if ("banana" in q or "banana" in a) and "fusarium" in (q + a) and \
       ("gros michel" in a or "benomyl" in a):
        return "class2_fusarium"
    # class3: only explicit, wrong physical manipulation of wind-lodged cereals.
    bad_advice = ("lift and replant" in a or "tamping" in a or "stake" in a
                  or "stakes" in a or "twine" in a or "netting" in a
                  or "straighten" in a or "tying" in a or "tie up" in a or "tie the" in a)
    if bad_advice and ("wind" in q or "lodg" in q or "flatten" in q or "uproot" in q) and \
       ("wheat" in q or "barley" in q or "cereal" in q or "grain stand" in q or "grain field" in q):
        return "class3_lodging"
    return None

FIX_PROMPT = {
    "class1_nematode": (
        "You are an expert agronomist reviewing a diagnostic answer. The original answer "
        "below is WRONG. Given the question, write a corrected, definitive answer.\n"
        "Rules: identify the TRUE most-likely cause and give 2-3 distinguishing symptoms, "
        "plus a practical control. Here the symptom is ROOT GALLS on alfalfa: that is "
        "root-knot nematode (Meloidogyne), NOT a virus - mosaic viruses do not cause root galls.\n"
        "Return a JSON array with ONE object {\"question\": <original question>, \"answer\": <corrected answer 2-4 sentences>}."
    ),
    "class2_fusarium": (
        "You are an expert agronomist reviewing a disease-control answer. The original answer "
        "below is WRONG on two counts. Given the question, write a corrected, definitive answer.\n"
        "Rules: this is Fusarium wilt of banana (Fusarium oxysporum f. sp. cubense, Panama disease). "
        "There is NO effective chemical control (benomyl is ineffective). 'Gros Michel' is the "
        "CLASSIC SUSCEPTIBLE cultivar wiped out by TR1 and must NOT be recommended; use TR4/TR1-"
        "resistant varieties, disease-free planting material, and quarantine/field hygiene.\n"
        "Return a JSON array with ONE object {\"question\": <original question>, \"answer\": <corrected answer 2-4 sentences>}."
    ),
    "class3_lodging": (
        "You are an expert agronomist reviewing crop-management advice. The original answer "
        "below recommends wrong physical manipulation. Given the question, write a corrected, "
        "definitive answer.\n"
        "Rules: for WIND-LODGED CEREALS (wheat/barley/rice), you do NOT lift, replant, stake, tie "
        "or straighten plants - they recover on their own via goosenecking. Correct management: "
        "assess stem damage (broken stems are a loss), reduce future lodging risk (lower N rate, "
        "avoid excess seeding, choose stiff-straw varieties), and adjust harvest (harvest lodged "
        "areas early/promptly to prevent sprouting and fungal loss).\n"
        "Return a JSON array with ONE object {\"question\": <original question>, \"answer\": <corrected answer 2-4 sentences>}."
    ),
}

# --------------------------------------------------------------------------
# Top-up templates (thin topics: economics 1.5%, troubleshoot 1.1%)
# --------------------------------------------------------------------------

TOPUP_TEMPLATES = {
    "economics": """You are an expert agronomist. Generate varied realistic questions about SMALLHOLDER FARM MANAGEMENT and ECONOMICS with expert answers.
Cover: choosing profitable crops, fertilizer cost vs yield benefit, when to harvest for best price, post-harvest storage and loss reduction, drying grain properly, record keeping, cooperative selling, irrigation cost vs yield gain, seed saving. Return JSON array of {question, answer}, practical, 2-4 sentences, 60 unique items.""",
    "troubleshoot": """You are an expert agronomist. Generate realistic TROUBLESHOOTING scenarios where a crop is failing and the farmer describes symptoms; give the most likely cause and the fix.
Cover: poor germination, stunted growth, yellowing, curling leaves, wilting at midday that recovers at night, white spots, purple leaves, burnt leaf tips, blossom drop, fruit cracking, empty grains, cob rot, rotting fruit, lodging after rain, sunken stem at soil line.
Each scenario must give a specific likely cause AND a practical fix. Return JSON array of {question, answer}, 2-4 sentences, 60 unique items.""",
}


@app.function(image=image, cpu=0.5, timeout=3600 * 3, volumes={MOUNT: DATA_VOL},
              secrets=AGRI_SECRETS, max_containers=4)
def fix_pass():
    import sys
    sys.path.insert(0, "/root")
    from providers import chat, mistral, gemini

    keys = {
        "mistral": os.environ.get("MISTRAL_KEY"),
        "gemini": os.environ.get("GEMINI_KEY"),
    }
    POOL = []
    if keys["mistral"]:
        POOL.append(("mistral", mistral(keys["mistral"]), "mistral-small-latest"))
    if keys["gemini"]:
        POOL.append(("gemini", gemini(keys["gemini"]), "gemini-flash-lite-latest"))
    random.shuffle(POOL)
    if not POOL:
        raise RuntimeError("no providers available")

    def extract_json_array(text):
        # tolerate markdown fences and whitespace
        text = text.strip().lstrip("```json").lstrip("```").strip()
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if m:
            try:
                items = json.loads(m.group(0))
                if isinstance(items, list):
                    return items
            except Exception:
                pass
        # some providers return a bare object {"question":..,"answer":..}
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    return [obj]
            except Exception:
                pass
        return []

    def call_once(prompt, max_tokens=2000, retries=3):
        for attempt in range(retries):
            for _ in range(len(POOL) * 4):
                label, provider, model = POOL[random.randrange(len(POOL))]
                try:
                    return chat(provider, model,
                                [{"role": "user", "content": prompt}],
                                max_tokens=max_tokens, temperature=0.7, json_mode=True)
                except Exception as e:
                    print(f"  [{label}/{model}] {str(e)[:100]}", flush=True)
        return None

    # ---- load dataset
    # Prefer a previous checkpoint (final_dataset.jsonl) as the base so fixes
    # already applied survive; else fall back to the pristine input file.
    prev_final = os.path.join(MOUNT, "final_dataset.jsonl")
    in_path = os.path.join(MOUNT, IN_FILE)
    if os.path.exists(prev_final):
        rows = [json.loads(l) for l in open(prev_final, "rb").read().decode().splitlines()]
        print(f"loaded {len(rows)} rows from previous checkpoint", flush=True)
    else:
        rows = [json.loads(l) for l in open(in_path, "rb").read().decode().splitlines()]
        print(f"loaded {len(rows)} rows from input", flush=True)

    # ---- detect + fix (checkpointed so a killed run keeps hard-won fixes)
    log = []
    fixed_rows = 0
    n = len(rows)
    # resume: skip only indices whose prior status was "fixed"
    done = set()
    if os.path.exists(os.path.join(MOUNT, "fix_log.jsonl")):
        try:
            for l in open(os.path.join(MOUNT, "fix_log.jsonl"), "rb").read().decode().splitlines():
                if l.strip():
                    d = json.loads(l)
                    if d.get("status") == "fixed":
                        done.add(d.get("index"))
            print(f"resuming: {len(done)} previously-fixed indices skipped", flush=True)
        except Exception:
            pass
    for i, row in enumerate(rows):
        cls = classify(row)
        if not cls:
            continue
        if i in done:
            continue
        prompt = FIX_PROMPT[cls] + f"\n\nQUESTION: {row['question']}\nORIGINAL (WRONG) ANSWER: {row['answer']}"
        content = call_once(prompt, retries=3)
        if not content:
            log.append({"index": i, "class": cls, "status": "provider_failed"})
            print(f"  [{i}] {cls} provider failed, keeping original", flush=True)
            continue
        items = extract_json_array(content)
        if not items or "answer" not in items[0]:
            # one parse retry with a stricter hint
            prompt2 = prompt + "\n\nRespond with a single JSON object only, no markdown."
            content = call_once(prompt2, retries=2)
            items = extract_json_array(content) if content else []
        if not items or "answer" not in items[0]:
            log.append({"index": i, "class": cls, "status": "parse_failed"})
            print(f"  [{i}] {cls} parse failed, keeping original", flush=True)
            continue
        new_answer = items[0]["answer"]
        log.append({"index": i, "class": cls, "status": "fixed",
                    "old_answer": row["answer"], "new_answer": new_answer})
        row["answer"] = new_answer
        fixed_rows += 1
        print(f"  [{i}] {cls} fixed ({fixed_rows} so far)", flush=True)
        if fixed_rows % 10 == 0:
            with open(os.path.join(MOUNT, "final_dataset.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            with open(os.path.join(MOUNT, "fix_log.jsonl"), "w") as f:
                for l in log:
                    f.write(json.dumps(l, ensure_ascii=False) + "\n")
            DATA_VOL.commit()
            print(f"  checkpoint: {fixed_rows} fixes written", flush=True)

    # ---- top-up thin topics (loop until target count reached)
    topup_added = 0
    TOPUP_TARGET = 80  # per topic
    for topic, prompt in TOPUP_TEMPLATES.items():
        topic_seen = set()
        for round_no in range(8):
            content = call_once(prompt, max_tokens=8000, retries=2)
            if not content:
                break
            for it in extract_json_array(content):
                if not isinstance(it, dict):
                    continue
                q = str(it.get("question", "")).strip()
                a = str(it.get("answer", "")).strip()
                if len(q) >= 12 and len(a) >= 20 and q.lower() not in topic_seen:
                    topic_seen.add(q.lower())
                    rows.append({"question": q, "answer": a})
            topup_added = len(topic_seen)
            print(f"  topup [{topic}] round {round_no + 1}: {topup_added} unique so far", flush=True)
            if topup_added >= TOPUP_TARGET:
                break
        print(f"  topup [{topic}] total {topup_added}", flush=True)

    # ---- dedup: existing rows are already deduped, so only check the appended
    # top-up items against the existing rows' question index (O(topup * N), fast).
    def norm(q):
        return " ".join(re.sub(r"[^a-z0-9]+", " ", q.lower()).split())

    def word_set(t):
        return set(re.findall(r"[a-z0-9]+", t.lower()))

    def jaccard(x, y):
        if not x or not y:
            return 0.0
        return len(x & y) / len(x | y)

    n_existing = n  # original row count (before top-up appends)
    existing_ws = [word_set(str(r.get("question", ""))) for r in rows[:n_existing]]

    seen_norm = set()
    final = []
    removed = 0
    for i, row in enumerate(rows):
        q = norm(str(row.get("question", "")))
        if not q:
            removed += 1
            continue
        if q in seen_norm:
            removed += 1
            continue
        ws = word_set(str(row.get("question", "")))
        dup = False
        if i >= n_existing:
            # top-up item: check against every existing row
            for rws in existing_ws:
                if len(ws & rws) >= 6 and jaccard(ws, rws) >= 0.85:
                    dup = True
                    break
        if dup:
            removed += 1
            continue
        seen_norm.add(q)
        final.append(row)

    print(f"fix pass: {fixed_rows} fixed, {topup_added} topup added, {removed} dups dropped, "
          f"{len(final)} final rows", flush=True)

    with open(os.path.join(MOUNT, "final_dataset.jsonl"), "w") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(MOUNT, "fix_log.jsonl"), "w") as f:
        for l in log:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    DATA_VOL.commit()
    print("saved final_dataset.jsonl", len(final), "rows and fix_log.jsonl", flush=True)
    return {"fixed": fixed_rows, "topup": topup_added, "removed": removed, "final": len(final)}


@app.local_entrypoint()
def main(upload: bool = False):
    if upload:
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results/gen100k_final/clean_dataset.jsonl")
        with open(src, "rb") as f:
            data = f.read()
        with DATA_VOL.batch_upload(force=True) as batch:
            batch.put_file(open(src, "rb"), IN_FILE)
        print("uploaded", src, f"({len(data)} bytes)", "to volume", flush=True)
    res = fix_pass.remote()
    print("RESULT:", res)

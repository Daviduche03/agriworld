"""Generate 100k NEW clean agriculture QA pairs via multi-provider fan-out.

Targets the KNOWLEDGE GAP first: definitions (GDD, soil moisture terms), irrigation
& soil-water decisions, disease identification — our model's weak spots — then the
full agronomy spectrum. Uses providers.py and the Modal secret `agri-keys` plus the
existing Groq secrets.

Pulling providers: Mistral (reliable), Gemini (reliable), OpenRouter free (flaky),
NIM llama-3.3-70b (strong but throttled). Each worker shard picks providers
round-robin with per-provider backoff on 429/503/402.

Usage: modal run pipeline/gen_100k_modal.py --shards 8 --per-shard 300
"""

import json
import modal
from modal.mount import _Mount

MOUNT = "/data"
DATA_VOL = modal.Volume.from_name("agriworld-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("requests", "huggingface_hub", "datasets")
    .add_local_file("pipeline/providers.py", remote_path="/root/providers.py")
)

app = modal.App("agriworld-gen100k")

AGRI_SECRETS = [
    modal.Secret.from_name("agri-keys"),
    modal.Secret.from_name("groq-keys-b"),
]

# --------------------------------------------------------------------------
# Knowledge-gap weighted prompt templates.
# Each returns JSON array of {question, answer}. Rep-count per template in
# TEMPLATE_WEIGHTS controls the topic mix (sum used to allocate generation).
# --------------------------------------------------------------------------

TEMPLATES = [
    # ---- WEIGHT 12: definitions & agronomy concepts (highest - our biggest gap)
    ("definitions", """You are an expert agronomist. Generate varied realistic questions about the MEANING of common agriculture terms and concepts, with precise expert definitions.
Cover concepts like: growing degree days (GDD) and its formula, field capacity, permanent wilting point, available water capacity, evapotranspiration, transpiration, canopy, chlorophyll, photosynthesis in crops, node vs internode, anthesis, silking, tasseling, vernalization, stratification, scarification, allelopathy, cation exchange capacity, soil texture, loam, NPK meaning, micronutrients, macronutrients, humus, mulch, green manure, cover crop, crop rotation, intercropping, relay cropping, GMO, hybrid, open-pollinated variety, heirloom variety, fertigation, drip irrigation, sprinkler, furrow irrigation, deficit irrigation, salinization, alkalinity, leaching, runoff, percolation, aeration, dormancy, chilling requirement, hardpan, crusting, waterlogging, lodging, booting stage, milk stage, dent stage, black layer.
Each question asks WHAT a term means and WHY it matters for the crop. Give the exact technical definition plus a practical example. Return a JSON array of objects with keys "question" and "answer". Answers precise and correct, 2-4 sentences. Generate 25 unique items."""),
    # ---- WEIGHT 10: soil moisture / soil-water decision-making
    ("soil_moisture", """You are an expert agronomist. Generate varied realistic questions about SOIL MOISTURE and soil-water management, with expert answers.
Cover: how to tell if soil needs water (feel/squeeze test), field capacity vs wilting point interpretation, when to water sandy vs clay soil, drainage and waterlogging, salt buildup from irrigation, rain forecast decisions, timing irrigation by growth stage, overwatering symptoms, underwatering symptoms, seasonal moisture management.
Each question must have a DEFINITIVE decision or interpretation. Return JSON array of {question, answer}, practical and specific, 2-4 sentences, 25 unique items."""),
    # ---- WEIGHT 10: irrigation decisions by crop growth stage
    ("irrigation", """You are an expert agronomist. Generate varied realistic QUESTIONS about WHEN to irrigate specific crops at specific GROWTH STAGES, with expert answers.
Cover for maize, tomato, rice, wheat, potato, groundnut, pepper, cassava: vegetative stage needs, flowering/silking critical water, grain-fill, maturation/drying off (usually REDUCE or STOP water), ripening (no water needed - can harm quality), germination water needs.
Give a clear YES/NO/WHEN answer relative to the stage. Emphasize: at maturity/ripening MOST crops should NOT be irrigated; flowering is the most drought-sensitive stage. Return JSON array of {question, answer}, 2-4 sentences, 25 unique items."""),
    # ---- WEIGHT 10: soil chemistry, pH and liming
    ("soil_chem", """You are an expert agronomist. Generate varied realistic questions about SOIL CHEMISTRY, pH and fertility with expert answers.
Cover: soil pH meaning and ideal ranges per crop, raising pH with lime (rate guidance), lowering pH with sulfur, nutrient availability vs pH, zinc/iron/manganese deficiency symptoms and fixes, boron deficiency in crops, salt-affected soils, gypsum for sodic soil, CEC, organic matter %.
Give exact doses where possible (kg/ha) and crop-specific guidance. Return JSON array of {question, answer}, 2-4 sentences, 25 unique items."""),
    # ---- WEIGHT 10: crop disease identification
    ("disease_id", """You are an expert agronomist. Generate varied realistic questions where a farmer describes SYMPTOMS and asks what disease their crop has, with expert answers.
Give the MOST LIKELY diagnosis with 2-3 key distinguishing symptoms and a practical treatment (fungicide name + dose or cultural control).
Cover: tomato early blight (target spots, lower leaves), late blight (water-soaked, potato), Northern Corn Leaf Blight (cigar-shaped lesions along veins on maize), rust on wheat (rust-colored pustules), powdery mildew (white powder), downy mildew, anthracnose (sunken dark lesions, pepper/tomato), Fusarium wilt (yellowing then browning, vascular), bacterial wilt, rice blast (diamond-shaped spots), cassava mosaic virus (yellow-green mosaic), groundnut rosette.
Each answer must clearly identify ONE main disease by its distinctive symptoms. Return JSON array of {question, answer}, 2-4 sentences, 25 unique items."""),
    # ---- WEIGHT 8: nutrition & fertilizer
    ("nutrition", """You are an expert agronomist. Generate varied realistic questions about crop NUTRITION and FERTILIZER with expert answers.
Cover: NPK fertilizer selection and rates per crop, urea/SSP/MOP timing, nitrogen deficiency (yellow lower leaves), potassium deficiency (leaf edge scorch), phosphorus deficiency (purple leaves), micronutrient deficiencies (Zn, B, Fe, Mn) and fixes, organic vs synthetic, split application, foliar feeding, manure composting, fertigation rates.
Give exact doses (kg/ha or g/plant) and timing. Return JSON array of {question, answer}, 2-4 sentences, 25 unique items."""),
    # ---- WEIGHT 8: pests & weed management
    ("pest_weed", """You are an expert agronomist. Generate varied realistic questions about PEST and WEED management with expert answers.
Cover: fall armyworm on maize, stem borers, aphids, whitefly, mealybug, fruit fly (tomato/pepper/mango), mites, cutworms, termites, rodents; specific control (insecticide name + dose, timing); weed control pre/post-emergence, mulching, hoeing; IPM.
Give specific action + dose and timing. Return JSON array of {question, answer}, 2-4 sentences, 25 unique items."""),
    # ---- WEIGHT 8: crop-specific agronomy (maize, tomato, rice, cassava)
    ("crop_specific", """You are an expert agronomist. Generate varied realistic questions about GROWING SPECIFIC CROPS WELL with expert answers.
Cover: maize (spacing, population, growth stages, critical periods), tomato (staking, pruning, blossom-end rot, fruit set), rice (flooding depths, transplanting, paddy), cassava (sandy soil, cuttings, harvesting), groundnut (pod formation, harvesting when pegs mature), pepper (transplant shock, diseases).
Give exact agronomic numbers (spacing cm, plants/ha, NPK rate). Return JSON array of {question, answer}, 2-4 sentences, 25 unique items."""),
    # ---- WEIGHT 8: climate & weather response
    ("climate", """You are an expert agronomist. Generate varied realistic questions about RESPONDING TO CLIMATE and WEATHER with expert answers.
Cover: heat stress, cold/frost protection (mulching, irrigation, covers), drought contingency, flooding/waterlogging response, prolonged rain, hail damage recovery, wind, planting windows, seasonal planning for wet vs dry season, shade, windbreaks, climate-resilient practices, mulching for moisture.
Give practical DEFENSIBLE action. Return JSON array of {question, answer}, 2-4 sentences, 25 unique items."""),
    # ---- WEIGHT 8: troubleshooting crop failure scenarios
    ("troubleshoot", """You are an expert agronomist. Generate realistic TROUBLESHOOTING scenarios where a crop is failing and the farmer describes symptoms; give the most likely cause and the fix.
Cover: poor germination, stunted growth, yellowing, curling leaves, wilting at midday that recovers at night, white spots, purple leaves, burnt leaf tips, blossom drop, fruit cracking, empty grains, cob rot, rotting fruit, lodging after rain, sunken stem at soil line.
Each scenario must give a specific likely cause AND a practical fix. Return JSON array of {question, answer}, 2-4 sentences, 25 unique items."""),
    # ---- WEIGHT 6: farm management & economics
    ("economics", """You are an expert agronomist. Generate varied realistic questions about SMALLHOLDER FARM MANAGEMENT and ECONOMICS with expert answers.
Cover: choosing profitable crops, fertilizer cost vs yield benefit, when to harvest for best price, post-harvest storage and loss reduction, drying grain properly, record keeping, cooperative selling, irrigation cost vs yield gain, seed saving. Return JSON array of {question, answer}, practical, 2-4 sentences, 25 unique items."""),
    # ---- WEIGHT 6: organic & sustainable farming
    ("organic", """You are an expert agronomist. Generate varied realistic questions about ORGANIC and sustainable practices with expert answers.
Cover: organic pest control (neem, garlic, soap sprays, botanical), composting (carbon:nitrogen, turning), green manure (legumes), crop rotation benefits, intercropping, mulching methods, natural fertilizers (compost tea, bone meal), biochar, cover crops, no-till. Return JSON array of {question, answer}, 2-4 sentences, 25 unique items."""),
]

# weight -> fraction of overall workload for that template
TEMPLATE_WEIGHTS = {
    "definitions": 14,
    "soil_moisture": 11,
    "irrigation": 11,
    "soil_chem": 10,
    "disease_id": 10,
    "nutrition": 8,
    "pest_weed": 8,
    "crop_specific": 8,
    "climate": 8,
    "troubleshoot": 7,
    "economics": 3,
    "organic": 3,
}
TOTAL_WEIGHT = sum(TEMPLATE_WEIGHTS.values())


def template_by_name(name):
    return next(t for t in TEMPLATES if t[0] == name)


def build_shards(n_shards: int, per_shard: int):
    """Allocate generation work across shards proportional to weights."""
    total_reps = n_shards * per_shard  # each rep = one provider call (~40 items)
    rounds = {name: int(total_reps * w / TOTAL_WEIGHT) for name, w in TEMPLATE_WEIGHTS.items()}
    # spread into per-shard buckets
    shard_work = []
    for si in range(n_shards):
        assigned = []
        for name, n in rounds.items():
            base, extra = divmod(n, n_shards)
            cnt = base + (1 if si < extra else 0)
            if cnt > 0:
                assigned.append((name, cnt))
        shard_work.append(assigned)
    return shard_work


# --------------------------------------------------------------------------
# Generation worker
# --------------------------------------------------------------------------

@app.function(image=image, cpu=0.5, timeout=3600 * 6, volumes={MOUNT: DATA_VOL},
              secrets=AGRI_SECRETS, max_containers=8)
def gen_shard(shard_idx: int, work: list, out_name: str = "gen100k"):
    import os
    import random
    import json
    import time
    import sys
    sys.path.insert(0, "/root")
    from providers import (
        chat, mistral, gemini, openrouter,
    )

    keys = {
        "mistral": os.environ.get("MISTRAL_KEY"),
        "openrouter": os.environ.get("OPENROUTER_KEY"),
        "nim": os.environ.get("NIM_KEY"),
        "gemini": os.environ.get("GEMINI_KEY"),
        "groq1": os.environ.get("GROQ_KEY_1"),
        "groq2": os.environ.get("GROQ_KEY_2"),
        "groq3": os.environ.get("GROQ_KEY_3"),
    }

    # Provider pool: (label, provider, model). OpenRouter free, NIM and Groq
    # excluded for GENERATION: they throttle-once-then-sleep (up to 260s backoffs)
    # while the container is still billed full price, killing cost-per-item.
    POOL = []
    if keys["mistral"]:
        POOL.append(("mistral", mistral(keys["mistral"]), "mistral-small-latest"))
        POOL.append(("mistral", mistral(keys["mistral"]), "mistral-small-latest"))
    if keys["gemini"]:
        POOL.append(("gemini", gemini(keys["gemini"]), "gemini-flash-lite-latest"))
        POOL.append(("gemini", gemini(keys["gemini"]), "gemini-3.5-flash-lite"))
    random.shuffle(POOL)

    def extract_json_array(text):
        import re
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if not m:
            return []
        try:
            items = json.loads(m.group(0))
            return items if isinstance(items, list) else []
        except Exception:
            return []

    def flatten_answer(a):
        """Mistral JSON mode sometimes returns {answer: {definition: ...}} or {answer: {answer: ...}}.
        Collapse nested dicts to a single clean string."""
        if isinstance(a, str):
            return a.strip()
        if isinstance(a, dict):
            parts = []
            for v in a.values():
                if isinstance(v, str):
                    parts.append(v.strip())
                elif isinstance(v, dict):
                    for vv in v.values():
                        if isinstance(vv, str):
                            parts.append(vv.strip())
                        elif isinstance(vv, dict):
                            for vvv in vv.values():
                                if isinstance(vvv, str):
                                    parts.append(vvv.strip())
            return " ".join(parts).strip()
        if isinstance(a, list):
            return " ".join(str(x) for x in a).strip()
        return str(a).strip()

    cooldown_until = {}  # "label/model" -> epoch seconds; provider skipped until this

    def call_provider(label, provider, model, template_text):
        """Return [items] on success, or None to signal 'skip this provider now'
        (throttled / failed). Never sleeps through a long backoff - the caller
        just moves on to the next provider in the pool."""
        for try_n in (1, 2):
            try:
                content = chat(
                    provider, model,
                    [{"role": "user", "content": template_text}],
                    max_tokens=4000, temperature=0.9, json_mode=True,
                )
                return extract_json_array(content)
            except Exception as e:
                msg = str(e)
                if "429" in msg or "503" in msg or "ResourceExhausted" in msg:
                    wait = min(8 * (2 ** try_n) + random.uniform(1, 4), 300)
                    cooldown_until[f"{label}/{model}"] = time.time() + wait
                    print(f"  [{label}/{model}] throttled, cooldown {wait:.0f}s", flush=True)
                    return None
                if "402" in msg:
                    continue
                print(f"  [{label}/{model}] error: {msg[:120]}", flush=True)
                time.sleep(1)
        return None

    # acceptance filter
    def is_valid(item, seen):
        if not isinstance(item, dict):
            return False
        q = str(item.get("question", "")).strip()
        a = flatten_answer(item.get("answer", ""))
        if not q or not a:
            return False
        if len(q) < 12 or len(a) < 20:
            return False
        if q.lower() in seen:
            return False
        if any(bad in q.lower() for bad in ["as an ai", "i am an ai", "api"]):
            return False
        return True

    random.seed(1000 + shard_idx)
    seen = set()
    collected = []
    provider_idx = 0
    out_path = os.path.join(MOUNT, f"{out_name}_{shard_idx}.json")
    last_saved = 0

    def save_progress():
        with open(out_path, "w") as f:
            json.dump(collected, f)
        DATA_VOL.commit()
        print(f"  shard{shard_idx} checkpoint saved: {len(collected)} items", flush=True)

    for name, reps in work:
        template_text = template_by_name(name)[1]
        made = 0
        while made < reps:
            items = None
            for attempt in range(len(POOL) * 2):
                now = time.time()
                i = provider_idx % len(POOL)
                provider_idx += 1
                label, provider, model = POOL[i]
                if cooldown_until.get(f"{label}/{model}", 0) > now:
                    continue  # provider still cooling down: try the next one
                items = call_provider(label, provider, model, template_text)
                if items is not None:
                    break
                time.sleep(0.5)
            if items is None:
                # every provider throttled: wait for the earliest cooldown instead
                # of hammering; then immediately continue production.
                now = time.time()
                wait = max(1.0, min(cooldown_until.values()) - now)
                print(f"  shard{shard_idx} all providers throttled, awaiting {wait:.0f}s", flush=True)
                time.sleep(wait)
                continue
            for it in items:
                try:
                    if is_valid(it, seen):
                        seen.add(it["question"].lower())
                        collected.append({"question": it["question"],
                                          "answer": flatten_answer(it.get("answer", ""))})
                except Exception:
                    continue
            made += 1
            print(f"  shard{shard_idx} [{name}] call done ({len(items)} raw, {len(collected)} kept, target {reps})", flush=True)
            if len(collected) - last_saved >= 100:
                save_progress()
                last_saved = len(collected)
            time.sleep(random.uniform(0.5, 2.0))

    save_progress()
    print(f"  shard{shard_idx} DONE: {len(collected)} items -> {out_path}", flush=True)
    return len(collected)


@app.local_entrypoint()
def main(shards: int = 10, per_shard: int = 400, out_name: str = "gen100k"):
    work = build_shards(shards, per_shard)
    for si, w in enumerate(work):
        print(f"shard {si}: {w}")
    results = list(gen_shard.map(range(shards), work))
    print("TOTAL:", sum(results), flush=True)
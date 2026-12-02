"""Goal 2: Generate high-quality synthetic agriculture QA via Qwen3.6-27b on Modal.

Targets the GAP in our data: irrigation/soil-water/climate DECISION reasoning,
plus vision QA from crop images. Uses Groq keys (2, rotated) via Modal.

Usage: modal run pipeline/gen_goal2_modal.py --n-per-prompt 200 --seed 0
"""

import modal

DATA_VOL = modal.Volume.from_name("agriworld-data", create_if_missing=True)
MOUNT = "/data"

image = modal.Image.debian_slim(python_version="3.12").pip_install("requests", "huggingface_hub", "datasets", "pillow")

app = modal.App("agriworld-goal2-gen")

GROQ_SECRETS = [
    modal.Secret.from_name("groq-key-1b"),  # GROQ_KEY_1
    modal.Secret.from_name("groq-key-2b"),  # GROQ_KEY_2
    modal.Secret.from_name("groq-key-3"),   # GROQ_KEY_3
]

# Prompt templates that generate targeted, high-value agriculture reasoning QA.
# Covers the FULL spectrum: irrigation/water, soil conditions, crop diseases
# across many crops, pests/weeds, nutrition, climate, and crop-specific practice.
PROMPT_TEMPLATES = [
    # 1. Irrigation & soil-water decisions
    """You are an expert agronomist. Generate varied realistic questions farmers ask about irrigation and soil-water management, with expert answers.
Covers: when to irrigate by growth stage, drought response, soil moisture interpretation (field capacity, wilting point), overwatering vs underwatering, deficit irrigation, water in sandy vs clay soil, rain forecast decisions, drip vs sprinkler, saline irrigation water.
Vary the crops: maize, tomato, rice, wheat, potato, cassava, banana, groundnut, pepper.
Return a JSON array of objects with keys "question" and "answer". Each answer practical, specific, 2-4 sentences. Generate 50 unique items.""",
    # 2. Soil conditions & chemistry
    """You are an expert agronomist. Generate varied realistic questions about soil conditions and chemistry, with expert answers.
Covers: soil pH and liming, NPK and secondary nutrients, organic matter, soil texture (sandy/clay/loam) and its implications, soil testing interpretation, nutrient deficiency symptoms (yellowing, purpling, necrosis), salt buildup and salinity, drainage and waterlogging, cation exchange capacity, composting and manure.
Vary the crops. Return a JSON array of objects with keys "question" and "answer". Answers practical and specific, 2-4 sentences. Generate 50 unique items.""",
    # 3. Crop diseases across many crops
    """You are an expert agronomist. Generate varied realistic questions about diagnosing and managing crop diseases across many crops, with expert answers.
Covers: blight, rust, leaf spot, mildew (powdery/downy), wilt, rot (root/stem/fruit), mosaic virus, smut, anthracnose, late/early blight on tomato-potato.
For each: symptoms to identify it, which crop, and a practical treatment (fungicide name + dose, cultural practice).
Vary crops: tomato, potato, rice, wheat, maize, cassava, groundnut, pepper, cucumber, citrus, banana, cocoa.
Return a JSON array of objects with keys "question" and "answer". Answers practical and specific, 2-4 sentences. Generate 50 unique items.""",
    # 4. Pests & weeds
    """You are an expert agronomist. Generate varied realistic questions about pest and weed management, with expert answers.
Covers: caterpillars, aphids, whitefly, mealybug, stem borer, fruit fly, mites, termites, rodents; weed control (pre-emergence/post-emergence herbicides, manual weeding, mulching); integrated pest management.
Vary crops and give specific control measures (insecticide name + dose, or cultural method).
Return a JSON array of objects with keys "question" and "answer". Answers practical, 2-4 sentences. Generate 50 unique items.""",
    # 5. Crop nutrition & fertilizer
    """You are an expert agronomist. Generate varied realistic questions about crop nutrition and fertilization, with expert answers.
Covers: NPK fertilizer selection and doses, urea/SSP/MOP application, micronutrients (zinc, boron, iron, manganese), organic vs synthetic, split application timing, fertigation, deficiency correction, manure composting.
Vary crops: maize, rice, wheat, tomato, cassava, vegetables.
Return a JSON array of objects with keys "question" and "answer". Answers practical, 2-4 sentences. Generate 50 unique items.""",
    # 6. Climate / weather decisions
    """You are an expert agronomist. Generate varied realistic questions about responding to climate and weather, with expert answers.
Covers: heat stress, frost protection, drought contingency, flooding damage, planting windows, rainfall patterns, seasonal planning, climate-resilient practices, mulching to retain moisture, shading.
Return a JSON array of objects with keys "question" and "answer". Answers practical, 2-4 sentences. Generate 50 unique items.""",
    # 7. Maize-specific (our core crop)
    """You are an expert agronomist. Generate varied realistic questions specific to MAIZE (corn) cultivation, with expert answers.
Covers: maize growth stages (emergence, vegetative, flowering/silking, grain-fill, maturity), water needs per stage, critical stress periods, fertilizer timing, yield factors, spacing and population, hybrid vs open-pollinated, common maize diseases and pests.
Return a JSON array of objects with keys "question" and "answer". Answers practical, 2-4 sentences. Generate 50 unique items.""",
    # 8. General farm decision scenarios
    """You are an expert agronomist. Generate varied realistic SCENARIO questions a farmer would ask, with expert answers.
Each question describes a specific field situation (crop, symptom, soil, weather) and asks what to do. Examples: "My tomato leaves are yellowing and curling, what could be wrong?", "It rained heavily for 3 days and my maize is waterlogged, what should I do?", "My soil test says pH 5.2 for groundnut, how do I fix it?"
Vary crops, symptoms, soils, weather. Return a JSON array of objects with keys "question" and "answer". Answers practical, 2-4 sentences. Generate 50 unique items.""",
    # 9. Troubleshooting crop failure scenarios
    """You are an expert agronomist. Generate realistic troubleshooting scenarios where a crop is failing and the farmer describes symptoms; give the likely cause and fix.
Covers: poor germination, stunted growth, yellow leaves, leaf curling, wilting, poor fruiting, fruit drop, root rot, lodging, empty grains.
Each Q describes symptoms + conditions; each A gives most likely cause + practical fix. Vary crops. Return JSON array of {question, answer}, 2-4 sentences, 50 items.""",
    # 10. Soil + crop paired questions
    """You are an expert agronomist. Generate questions that pair a specific soil condition with a specific crop and ask what to do.
Examples: "How should I manage acidic soil for cassava?", "My maize field is waterlogged clay, what then?", "Sandy soil and dry season for tomato — how do I irrigate?", "Salty soil for rice, what adjustments?"
Return JSON array of {question, answer}, practical and specific, 2-4 sentences, 50 items.""",
    # 11. Organic / sustainable farming
    """You are an expert agronomist. Generate realistic questions about organic and sustainable farming practices, with expert answers.
Covers: organic pest control, compost and manure application, green manure, crop rotation, intercropping, mulching, natural fertilizers, biochar, no-till.
Return JSON array of {question, answer}, practical, 2-4 sentences, 50 items.""",
    # 12. Smallholder economics & farm management
    """You are an expert agronomist. Generate realistic questions about smallholder farm management and economics, with expert answers.
Covers: choosing profitable crops, fertilizer cost vs yield, when to harvest for best price, storage and post-harvest loss, farm record keeping, cooperative selling, irrigation cost vs water saving.
Return JSON array of {question, answer}, practical and specific, 2-4 sentences, 50 items.""",
]


def groq_chat(api_keys, messages, max_tokens=1200, temperature=0.8, key_idx=0):
    import requests
    import time
    api_key = api_keys[key_idx % len(api_keys)]
    for attempt in range(8):
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "qwen/qwen3.6-27b",
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "reasoning_effort": "none",
                    "response_format": {"type": "json_object"},
                },
                timeout=120,
            )
            if r.status_code == 429:
                # rotate to the NEXT key in the list on every 429
                key_idx = (key_idx + 1) % len(api_keys)
                api_key = api_keys[key_idx]
                wait = 5 * (2 ** attempt)
                print(f"  429 on key {key_idx}, retry in {wait}s", flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except requests.exceptions.HTTPError as e:
            if "429" in str(e):
                key_idx = (key_idx + 1) % len(api_keys)
                api_key = api_keys[key_idx]
                wait = 5 * (2 ** attempt)
                print(f"  429 on key {key_idx}, retry in {wait}s", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("rate limited after retries")


def extract_json_array(text):
    import json, re
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return []
    try:
        return json.loads(m.group(0))
    except Exception:
        return []


@app.function(image=image, cpu=4, timeout=3600 * 4, volumes={MOUNT: DATA_VOL}, secrets=GROQ_SECRETS)
def gen_synthetic(seed: int, per_prompt: int, out_name: str):
    import json
    import os
    import random

    api_keys = [os.environ["GROQ_KEY_1"], os.environ["GROQ_KEY_2"], os.environ["GROQ_KEY_3"]]
    random.seed(seed)
    all_items = []
    for t_idx, template in enumerate(PROMPT_TEMPLATES):
        # rotate prompts; repeat per_prompt/50 times for volume
        for rep in range(max(1, per_prompt // 50)):
            try:
                content = groq_chat(api_keys, [{"role": "user", "content": template}],
                                    temperature=0.8, key_idx=(t_idx + rep) % 3)
                items = extract_json_array(content)
                all_items.extend(items)
                print(f"template {t_idx} rep {rep}: got {len(items)} items (total {len(all_items)})", flush=True)
            except Exception as e:
                print(f"template {t_idx} rep {rep}: ERR {str(e)[:80]}", flush=True)
    # dedupe
    seen = set()
    uniq = []
    for it in all_items:
        q = it.get("question", "")
        if q and q not in seen:
            seen.add(q)
            uniq.append({"question": q, "answer": it.get("answer", "")})
    print(f"total unique: {len(uniq)}", flush=True)
    out_path = os.path.join(MOUNT, out_name)
    with open(out_path, "w") as f:
        json.dump(uniq, f)
    DATA_VOL.commit()
    print(f"saved {out_path}", flush=True)


@app.local_entrypoint()
def main(seed: int = 0, per_prompt: int = 200, out_name: str = "goal2_synthetic.json"):
    gen_synthetic.remote(seed, per_prompt, out_name)
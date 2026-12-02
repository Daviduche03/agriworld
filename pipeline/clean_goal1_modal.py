"""Goal 1: Regenerate/clean QA pairs into higher quality on Modal.

Uses Qwen3.6-27b via Groq (2 keys, rotated) to:
  Stage A: quality-score each pair (keep/drop) - batch, cheap
  Stage B: regenerate weak/short answers into proper content
Then push results to HuggingFace.

Usage: modal run pipeline/clean_goal1_modal.py --max-n 2000 --stage both
"""

import os

import modal

DATA_VOL = modal.Volume.from_name("agriworld-data", create_if_missing=True)
MOUNT = "/data"
RESULTS = "/results"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("requests", "huggingface_hub", "datasets")
)

app = modal.App("agriworld-goal1-clean")

# Both Groq keys in one secret (GROQ_KEY_1, GROQ_KEY_2) so we can rotate across them.
GROQ_SECRETS = [modal.Secret.from_name("groq-keys")]


def groq_chat(api_keys, messages, max_tokens=200, temperature=0.3, key_idx=0):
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
                },
                timeout=90,
            )
            if r.status_code == 429:
                # switch to the other key on rate limit
                api_key = api_keys[(key_idx + 1) % len(api_keys)]
                wait = 6 * (2 ** attempt)
                print(f"  429 (key {key_idx}), switching key, retry in {wait}s", flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except requests.exceptions.HTTPError as e:
            if "429" in str(e):
                api_key = api_keys[(key_idx + 1) % len(api_keys)]
                wait = 6 * (2 ** attempt)
                print(f"  429, switching key, retry in {wait}s", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("rate limited after retries")


@app.function(image=image, cpu=4, timeout=3600 * 4, volumes={MOUNT: DATA_VOL},
              secrets=GROQ_SECRETS)
def clean_goal1(max_n: int, chunk_start: int = 0, chunk_size: int = 500):
    import json
    import os
    import time

    # both keys available; rotate per request
    api_keys = [os.environ["GROQ_KEY_1"], os.environ["GROQ_KEY_2"]]
    with open(os.path.join(MOUNT, "goal1_input.json")) as f:
        pairs = json.load(f)
    chunk = pairs[chunk_start:chunk_start + chunk_size]
    print(f"processing {len(chunk)} pairs (start={chunk_start})", flush=True)

    out = []
    for i, p in enumerate(chunk):
        q, a = p["question"], p["answer"]
        key_idx = i % 2  # alternate keys
        try:
            # Stage A: quality score
            score_prompt = (
                "Rate this agriculture Q&A pair 0-10 for usefulness in training a crop advisor.\n"
                f"Q: {q}\nA: {a}\n\n"
                "Reply with ONLY a number 0-10. 0=useless/empty, 10=excellent detailed advice."
            )
            score = groq_chat(api_keys, [{"role": "user", "content": score_prompt}], max_tokens=10, temperature=0.0, key_idx=key_idx)
            try:
                score = int(score.strip().split()[0])
            except Exception:
                score = 5
            if score < 5:
                # Stage B: regenerate weak answer
                regen_prompt = (
                    "Rewrite this as a proper, complete, helpful agriculture answer for a farmer.\n"
                    f"Question: {q}\nOriginal weak answer: {a}\n\n"
                    "Provide a complete, accurate, practical answer (2-4 sentences)."
                )
                new_a = groq_chat(api_keys, [{"role": "user", "content": regen_prompt}], max_tokens=150, temperature=0.4, key_idx=key_idx + 1)
                out.append({"question": q, "answer": new_a, "score": score, "regenerated": True})
            else:
                out.append({"question": q, "answer": a, "score": score, "regenerated": False})
        except Exception as e:
            out.append({"question": q, "answer": a, "score": -1, "error": str(e)[:100]})
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(chunk)} done", flush=True)
        if (i + 1) % 10 == 0:
            time.sleep(0.5)  # pace to stay within per-key rate limits

    result_path = os.path.join(MOUNT, f"goal1_clean_{chunk_start}.json")
    with open(result_path, "w") as f:
        json.dump(out, f)
    DATA_VOL.commit()
    print(f"saved {result_path} ({len(out)} pairs)", flush=True)


@app.local_entrypoint()
def main(max_n: int = 500, stage: str = "both", chunk_start: int = 0, chunk_size: int = 500):
    import os
    import json

    # upload goal1_input if missing (ignore already-exists errors)
    local = "/Users/apple/Documents/code/python/pytorch-research/agriworld/data/goal1_input.json"
    try:
        with DATA_VOL.batch_upload() as b:
            b.put_file(local, "/goal1_input.json")
        print("Uploading data...", flush=True)
    except Exception as e:
        if "already exists" in str(e) or "AlreadyExists" in str(e):
            print("goal1_input.json already present, skipping upload", flush=True)
        else:
            raise
    print("Running cleaning...", flush=True)
    clean_goal1.remote(max_n, chunk_start, chunk_size)
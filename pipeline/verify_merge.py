import modal

DATA_VOL = modal.Volume.from_name("agriworld-data", create_if_missing=True)
MOUNT = "/data"
image = modal.Image.debian_slim(python_version="3.12").pip_install("datasets", "huggingface_hub[hf_xet]")
app = modal.App("agriworld-verify-merge")
HF_SECRET = modal.Secret.from_name("huggingface-token")


@app.function(image=image, secrets=[HF_SECRET], timeout=900, volumes={MOUNT: DATA_VOL})
def verify(repo: str = "Daviduche03/agriworld-qa-upsampled") -> dict:
    import json

    from datasets import load_dataset

    with open(f"{MOUNT}/upsample_dataset.jsonl") as f:
        ups = [json.loads(l) for l in f]

    ds = load_dataset(repo, split="train")
    q_to_ans = {str(ds[i]["question"]).strip().lower(): str(ds[i]["answer"]).strip() for i in range(len(ds))}

    matched = 0
    mismatched = []
    for r in ups:
        key = r["question"].strip().lower()
        expected = r["answer"].strip()
        actual = q_to_ans.get(key)
        if actual is None:
            mismatched.append((key[:60], "NOT_FOUND"))
        elif actual == expected:
            matched += 1
        else:
            mismatched.append((key[:60], "DIFFERS"))

    print(f"upsample rows: {len(ups)} | exact answer match in repo: {matched}", flush=True)
    print(f"mismatch count: {len(mismatched)}", flush=True)
    for m in mismatched[:5]:
        print("  ", m, flush=True)
    return {"upsample": len(ups), "exact_matches_in_repo": matched, "mismatches": len(mismatched)}


@app.local_entrypoint()
def main(repo: str = "Daviduche03/agriworld-qa-upsampled"):
    verify.remote(repo)
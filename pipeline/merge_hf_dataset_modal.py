"""Merge the upsampled rows into a new HF dataset, non-destructively.

The original `agriworld-qa` repo is left untouched. This publishes a merged
dataset (`<user>/agriworld-qa-upsampled`) with question/answer only so a
future retrain can consume it via `--dataset_id`.

Steps:
1. Upload the local upsample JSONL to the agriworld-data volume.
2. In-cloud: load existing `agriworld-qa`, dedupe against it, append upsample
   rows, keep only question/answer columns, push to the new repo.
"""
import modal

DATA_VOL = modal.Volume.from_name("agriworld-data", create_if_missing=True)
MOUNT = "/data"
LOCAL_UPSAMPLE = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results/gen100k_final/upsample_dataset.jsonl"

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub[hf_xet]", "datasets"
)
app = modal.App("agriworld-merge-hf-dataset")
HF_SECRET = modal.Secret.from_name("huggingface-token")


@app.function(image=image, cpu=4, timeout=1800, volumes={MOUNT: DATA_VOL}, secrets=[HF_SECRET])
def merge_and_push(
    base_repo: str,
    out_repo: str,
    upsample_file: str,
) -> dict:
    import json
    import os

    from datasets import Dataset, concatenate_datasets, load_dataset

    token = os.environ["HF_TOKEN"]

    print(f"Loading base {base_repo}", flush=True)
    base = load_dataset(base_repo, split="train", token=token)
    print(f"base rows: {len(base)} | cols: {base.column_names}", flush=True)

    with open(os.path.join(MOUNT, upsample_file)) as f:
        ups = [json.loads(l) for l in f]
    print(f"upsample candidate rows: {len(ups)}", flush=True)

    existing_q = {}
    for i, q in enumerate(base["question"]):
        existing_q.setdefault(q.strip().lower(), []).append(i)
    print(f"base unique questions: {len(existing_q)}", flush=True)

    # Rebuild the base rows as a list so we can overwrite answers in place.
    base_rows = [{"question": q, "answer": a} for q, a in zip(base["question"], base["answer"])]
    replaced = 0
    new_rows = []
    seen_new = set()
    for r in ups:
        q = r["question"].strip()
        key = q.lower()
        idxs = existing_q.get(key)
        if idxs:
            for idx in idxs:
                base_rows[idx]["answer"] = r["answer"].strip()
                replaced += 1
            continue
        if key in seen_new:
            continue
        seen_new.add(key)
        new_rows.append({"question": q, "answer": r["answer"].strip()})
    print(f"answers replaced (upsample landed on existing rows): {replaced}", flush=True)
    print(f"genuinely new questions appended: {len(new_rows)}", flush=True)

    if replaced == 0 and len(new_rows) == 0:
        print("Nothing to merge; aborting before push.", flush=True)
        return {"added": 0, "replaced": 0, "total": len(base)}

    if new_rows:
        ups_ds = Dataset.from_list(new_rows)
        merged = concatenate_datasets([Dataset.from_list(base_rows), ups_ds])
    else:
        merged = Dataset.from_list(base_rows)
    print(f"merged rows: {len(merged)}", flush=True)

    merged.push_to_hub(out_repo, private=True, token=token)
    print(f"Pushed merged dataset to {out_repo}", flush=True)

    # Verify round-trip.
    check = load_dataset(out_repo, split="train", token=token)
    return {
        "replaced": replaced,
        "added": len(new_rows),
        "total": len(check),
        "cols": check.column_names,
    }


@app.local_entrypoint()
def main(
    base_repo: str = "Daviduche03/agriworld-qa",
    out_repo: str = "Daviduche03/agriworld-qa-upsampled",
    upsample_file: str = "upsample_dataset.jsonl",
):
    try:
        import os

        with DATA_VOL.batch_upload(force=True) as b:
            b.put_file(LOCAL_UPSAMPLE, f"/{upsample_file}")
        print(f"Uploaded {upsample_file} to volume", flush=True)
    except Exception as e:
        print("upload warn:", e, flush=True)
    result = merge_and_push.remote(base_repo, out_repo, upsample_file)
    print("MERGE RESULT:", result, flush=True)
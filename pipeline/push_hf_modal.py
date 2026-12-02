"""Push the final merged dataset to HuggingFace."""
import json
import os

import modal

DATA_VOL = modal.Volume.from_name("agriworld-data", create_if_missing=True)
MOUNT = "/data"

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub", "datasets", "pillow"
)
app = modal.App("agriworld-push-hf")

HF_SECRET = modal.Secret.from_name("huggingface-token")


@app.function(image=image, cpu=4, timeout=3600, volumes={MOUNT: DATA_VOL}, secrets=[HF_SECRET])
def push(repo_id: str, src_file: str, hf_file: str, is_jsonl: bool = False):
    import os
    from datasets import Dataset
    import json

    token = os.environ["HF_TOKEN"]
    path = os.path.join(MOUNT, src_file)
    if is_jsonl:
        with open(path) as f:
            pairs = [json.loads(l) for l in f]
    else:
        with open(path) as f:
            pairs = json.load(f)
    ds = Dataset.from_list(pairs)
    print(f"dataset size: {len(ds)}")
    ds.push_to_hub(repo_id, private=True, token=token)
    print(f"pushed {repo_id}")


@app.local_entrypoint()
def main(repo_id: str = "Daviduche03/agriworld-qa", src_file: str = "combined_dataset.jsonl", is_jsonl: bool = True):
    # upload local final dataset if not present
    local = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results/gen100k_final/combined_dataset.jsonl"
    try:
        with DATA_VOL.batch_upload(force=True) as b:
            b.put_file(local, f"/{src_file}")
        print(f"Uploaded {src_file}", flush=True)
    except Exception as e:
        print("upload warn:", e, flush=True)
    push.remote(repo_id, src_file, "data.json", is_jsonl)
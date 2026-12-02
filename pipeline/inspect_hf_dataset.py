import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("datasets>=4.1.0", "huggingface_hub[hf_xet]>=0.34.0")
HF_SECRET = modal.Secret.from_name("huggingface-token")
app = modal.App("agriworld-inspect-hf-dataset")


@app.function(image=image, secrets=[HF_SECRET], timeout=10 * 60)
def inspect(dataset_id: str = "Daviduche03/agriworld-qa") -> dict:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi(token=True)
    info = api.dataset_info(dataset_id)
    sizes = {s.rfilename: s.size for s in info.siblings}
    print("FILES:", sizes, flush=True)

    ds = load_dataset(dataset_id, split="train", token=True)
    n = len(ds)
    print("TOTAL ROWS:", n, flush=True)
    cols = ds.column_names
    print("COLUMNS:", cols, flush=True)

    keys_lkp = []
    for i in range(min(60, n)):
        q = str(ds[i].get("question", "")).lower()
        if any(k in q for k in ["galls", "alfalfa", "gooseneck", "lodg", "banana", "smut", "black, powdery"]):
            keys_lkp.append((i, str(ds[i].get("question", ""))[:80]))
    print("KNOWN-FAIL MATCHES (first 60 rows):", keys_lkp, flush=True)

    upsample_markers = 0
    for i in range(n):
        a = str(ds[i].get("answer", "")).lower()
        if "meloidogyne" in a:
            upsample_markers += 1
    print("ROWS MENTIONING meloidogyne:", upsample_markers, flush=True)

    src = str(ds[0].get("source", "?"))
    print("FIRST ROW: q=", str(ds[0].get("question", ""))[:100], "| src=", src, "| keys=", list(ds[0].keys()), flush=True)
    return {"rows": n, "cols": cols, "files": sizes}
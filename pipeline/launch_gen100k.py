"""Detached launcher for the 100k generation shards.

Deploys/generates via the ALREADY-DEPLOYED app `agriworld-gen100k` so the
shards run detached and survive local network blips / laptop closure.

Usage: modal run pipeline/launch_gen100k.py --shards 10 --per-shard 400 --out-name gen100k

The local entrypoint fires each shard via Function.from_name().spawn() and
returns immediately (spawned tasks keep running in the deployed app).
"""

import modal

app = modal.App("agriworld-gen100k-launcher")


@app.local_entrypoint()
def main(shards: int = 10, per_shard: int = 400, out_name: str = "gen100k"):
    from pipeline.gen_100k_modal import build_shards, TOTAL_WEIGHT
    from modal import Function

    work = build_shards(shards, per_shard)
    fn = Function.from_name("agriworld-gen100k", "gen_shard")

    handles = []
    for shard_idx, w in enumerate(work):
        total = sum(c for _, c in w)
        print(f"spawning shard {shard_idx}: {total} calls {dict(w)}", flush=True)
        h = fn.spawn(shard_idx, w, out_name)
        handles.append(h)

    print(f"spawned {len(handles)} shards detached - they continue independently", flush=True)
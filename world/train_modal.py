"""Modal training for the agriculture world model.

Scales to many episodes/seeds on a GPU. The simulator is pure numpy, so the
image is light; the GRU trains fast on a GPU.

Usage:
    modal run world/train_modal.py --seeds 200 --epochs 60 --out world_model_big.pt
"""

import argparse

import modal

RESULTS_VOL = modal.Volume.from_name("agriworld-results", create_if_missing=True)
RESULTS_MOUNT = "/results"

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch", "numpy", "torchvision"
)

app = modal.App("agriworld-train")


@app.function(
    image=image,
    gpu="a10g",
    cpu=4,
    timeout=3600,
    volumes={RESULTS_MOUNT: RESULTS_VOL},
    secrets=[],
)
def train(seeds: int, epochs: int, hidden: int, seq_len: int, bs: int, lr: float, out: str):
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    from sim.models import MAIZE, LOAM, Field, Zone
    from sim.policies import MoistureThreshold, NoIrrigation, FixedSchedule, StageAwareThreshold
    from world.dataset import build_episodes_dataset
    from world.model import WorldModelGRU, train_epoch, evaluate

    def build_field():
        zones = [Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)]
        return Field(zones, latitude_deg=9.0, planting_doy=90, season_length=180)

    def policy_for_seed(seed):
        which = seed % 4
        if which == 0:
            return NoIrrigation()
        if which == 1:
            return FixedSchedule(mm=15.0, interval_days=21)
        if which == 2:
            return FixedSchedule(mm=[8.0, 20.0, 35.0][seed % 3], interval_days=[14, 7][seed % 2])
        return StageAwareThreshold()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)

    field = build_field()
    seeds_list = list(range(seeds))
    train_ds, val_ds, norm = build_episodes_dataset(
        field, "z1", seeds_list, seq_len=seq_len, policy=policy_for_seed,
    )
    print(f"train samples: {len(train_ds)}, val: {len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=4, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=4, persistent_workers=True)

    model = WorldModelGRU(hidden, 2).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val = float("inf")
    for epoch in range(epochs):
        tr = train_epoch(model, train_loader, optimizer, criterion, device)
        va = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        print(f"epoch {epoch+1}/{epochs} train {tr:.6f} val {va:.6f}", flush=True)
        if va < best_val:
            best_val = va
            torch.save({
                "model": model.state_dict(),
                "norm": norm,
                "hidden": hidden,
                "layers": 2,
                "seq_len": seq_len,
            }, os.path.join(RESULTS_MOUNT, out))

    RESULTS_VOL.commit()
    print(f"best val: {best_val:.6f} saved {out}", flush=True)
    return best_val


@app.local_entrypoint()
def main(seeds: int = 200, epochs: int = 60, hidden: int = 128, seq_len: int = 32,
         bs: int = 256, lr: float = 1e-3, out: str = "world_model_big.pt"):
    val = train.remote(seeds, epochs, hidden, seq_len, bs, lr, out)
    print("best val loss:", val)
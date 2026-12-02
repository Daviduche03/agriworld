import argparse
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.models import MAIZE, LOAM, Field, Zone
from sim.policies import MoistureThreshold, NoIrrigation, FixedSchedule, StageAwareThreshold
from world.dataset import build_episodes_dataset
from world.model import WorldModelGRU, train_epoch, evaluate

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def build_field():
    zones = [Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)]
    return Field(zones, latitude_deg=9.0, planting_doy=90, season_length=180)


def policy_for_seed(seed):
    """Cycle through diverse irrigation policies so the world model sees varied
    soil-water dynamics (saturated, deficit, rain-fed, stage-sensitive)."""
    which = seed % 4
    if which == 0:
        return NoIrrigation()
    if which == 1:
        return FixedSchedule(mm=15.0, interval_days=21)
    if which == 2:
        return FixedSchedule(mm=[8.0, 20.0, 35.0][seed % 3], interval_days=[14, 7][seed % 2])
    return StageAwareThreshold()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default="world_model_gru.pt")
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    field = build_field()
    seeds = list(range(args.seeds))
    train_ds, val_ds, norm = build_episodes_dataset(
        field, "z1", seeds, seq_len=args.seq_len, policy=policy_for_seed,
    )
    print(f"train samples: {len(train_ds)}, val samples: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=0)

    model = WorldModelGRU(args.hidden, args.layers).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    best_val = float("inf")
    for epoch in range(args.epochs):
        t0 = time.time()
        tr = train_epoch(model, train_loader, optimizer, criterion, device)
        va = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        print(f"epoch {epoch+1:3d}/{args.epochs}  train {tr:.6f}  val {va:.6f}  ({time.time()-t0:.1f}s)")
        if va < best_val:
            best_val = va
            torch.save({
                "model": model.state_dict(),
                "norm": norm,
                "hidden": args.hidden,
                "layers": args.layers,
                "seq_len": args.seq_len,
            }, os.path.join(RESULTS_DIR, args.out))
    print(f"best val loss: {best_val:.6f}")
    print(f"saved: {os.path.join(RESULTS_DIR, args.out)}")


if __name__ == "__main__":
    main()
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.models import MAIZE, LOAM, SANDY_LOAM, CLAY_LOAM, Field, Zone
from sim.policies import NoIrrigation, FixedSchedule, MoistureThreshold, StageAwareThreshold
from sim.simulator import Simulator
from sim.weather import WeatherSeason
from world.dataset import episode_to_arrays, SequenceDataset, build_normalizer, normalize_features, normalize_targets
from world.model import WorldModelGRU, train_epoch, evaluate

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

SOILS = [LOAM, SANDY_LOAM, CLAY_LOAM]
CLIMATES = ["seasonal", "drought", "intermittent", "heavy_rain"]


def policy_for(seed):
    which = seed % 4
    if which == 0:
        return NoIrrigation()
    if which == 1:
        return FixedSchedule(mm=15.0, interval_days=21)
    if which == 2:
        return FixedSchedule(mm=[8.0, 20.0, 35.0][seed % 3], interval_days=[14, 7][seed % 2])
    return StageAwareThreshold()


def gen_episode(seed):
    # Weight the mix: dominate with loam + normal (base condition it must stay good on),
    # but still cover sandy/clay/drought so it learns those dynamics too.
    soil = LOAM
    climate = "seasonal"
    r = seed % 10
    if r < 6:      # 60% base: loam / normal
        soil, climate = LOAM, "seasonal"
    elif r < 8:    # 20% soil diversity (loam still for climate variety)
        soil = [SANDY_LOAM, CLAY_LOAM][seed % 2]
        climate = "seasonal"
    else:          # 20% climate diversity (keep loam)
        soil = LOAM
        climate = ["drought", "intermittent", "heavy_rain"][(seed // 3) % 3]
    field = Field([Zone(name="z1", crop=MAIZE, soil=soil, area_ha=2.0)],
                  latitude_deg=9.0, planting_doy=90, season_length=180)
    weather = WeatherSeason(9.0, 90, 180, seed=seed, climate_profile=climate)
    sim = Simulator(field, weather)
    history = sim.simulate(policy_for(seed))
    feat, tgt = episode_to_arrays_manual(history, weather)
    return feat, tgt


def episode_to_arrays_manual(history, weather):
    """Mirror world.dataset.episode_to_arrays but build feature/target directly."""
    seq = []
    tgt = []
    for i, day in enumerate(history):
        zs = day["z1"]
        feat = [
            zs.swc_frac, zs.depletion_mm, zs.gdd, zs.stage_frac,
            zs.biomass_kg_ha, zs.stress_factor,
            weather.days[i]["t_min"], weather.days[i]["t_max"],
            weather.days[i]["rain_mm"], weather.days[i]["eto_mm"],
            zs.irrigation_used_mm,
        ]
        seq.append(feat)
        if i + 1 < len(history):
            nxt = history[i + 1]["z1"]
            tgt.append([nxt.swc_frac, nxt.depletion_mm, nxt.stress_factor, nxt.biomass_kg_ha])
    return np.array(seq[:-1], dtype=np.float32), np.array(tgt, dtype=np.float32)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="world_model_diverse.pt")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    n_episodes = 120
    ep_list = []
    for seed in range(n_episodes):
        f, t = gen_episode(seed)
        ep_list.append((f, t))

    all_seq = [f for f, t in ep_list]
    mean, std = build_normalizer(all_seq)

    n_val = max(1, int(n_episodes * 0.2))
    val_eps = ep_list[-n_val:]
    train_eps = ep_list[:-n_val]

    train_norm = [(normalize_features(f, mean, std), normalize_targets(t, mean, std)) for f, t in train_eps]
    val_norm = [(normalize_features(f, mean, std), normalize_targets(t, mean, std)) for f, t in val_eps]

    train_ds = SequenceDataset([f for f, t in train_norm], [t for f, t in train_norm], args.seq_len)
    val_ds = SequenceDataset([f for f, t in val_norm], [t for f, t in val_norm], args.seq_len)
    print(f"train {len(train_ds)} chunks, val {len(val_ds)} chunks")

    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=0)

    torch.manual_seed(args.seed)
    model = WorldModelGRU(args.hidden, 2).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    best_val = float("inf")
    for epoch in range(args.epochs):
        tr = train_epoch(model, train_loader, optimizer, criterion, device)
        va = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        print(f"epoch {epoch+1:3d}/{args.epochs}  train {tr:.6f}  val {va:.6f}")
        if va < best_val:
            best_val = va
            torch.save({"model": model.state_dict(), "norm": (mean, std), "hidden": args.hidden,
                        "layers": 2, "seq_len": args.seq_len}, os.path.join(RESULTS_DIR, args.out))
    print(f"best val loss: {best_val:.6f}")
    print(f"saved: {os.path.join(RESULTS_DIR, args.out)}")


if __name__ == "__main__":
    main()
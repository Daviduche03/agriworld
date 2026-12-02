import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.models import MAIZE, LOAM, SANDY_LOAM, CLAY_LOAM, Field, Zone
from sim.policies import NoIrrigation, FixedSchedule, MoistureThreshold, StageAwareThreshold
from sim.simulator import Simulator
from sim.weather import WeatherSeason
from world.model import WorldModelGRU, train_epoch, evaluate

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

N_STATE = 6
N_WEATHER = 4
N_ACTION = 1
N_SOIL = 3  # fc, wp, taw
N_FEATURES = N_STATE + N_WEATHER + N_ACTION + N_SOIL  # 14
N_TARGET = 4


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
    # weight toward base (loam/normal) but cover sandy/clay/drought
    soil = LOAM
    climate = "seasonal"
    r = seed % 10
    if r < 6:
        soil, climate = LOAM, "seasonal"
    elif r < 8:
        soil = [SANDY_LOAM, CLAY_LOAM][seed % 2]
        climate = "seasonal"
    else:
        soil = LOAM
        climate = ["drought", "intermittent", "heavy_rain"][(seed // 3) % 3]

    field = Field([Zone(name="z1", crop=MAIZE, soil=soil, area_ha=2.0)],
                  latitude_deg=9.0, planting_doy=90, season_length=180)
    weather = WeatherSeason(9.0, 90, 180, seed=seed, climate_profile=climate)
    sim = Simulator(field, weather)
    history = sim.simulate(policy_for(seed))

    # soil-conditioning features (constant per episode)
    # use a reference TAW at full root depth so it's comparable across soils
    fc, wp = soil.fc, soil.wp
    taw_full = (fc - wp) * soil.depth_m * 1000.0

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
            fc, wp, taw_full,
        ]
        seq.append(feat)
        if i + 1 < len(history):
            nxt = history[i + 1]["z1"]
            tgt.append([nxt.swc_frac, nxt.depletion_mm, nxt.stress_factor, nxt.biomass_kg_ha])
    return np.array(seq[:-1], dtype=np.float32), np.array(tgt, dtype=np.float32)


class SeqDataset(Dataset):
    def __init__(self, feats, tgts, seq_len=32):
        self.chunks = []
        for f, t in zip(feats, tgts):
            for s in range(0, len(f) - seq_len + 1, seq_len):
                self.chunks.append((f[s:s + seq_len], t[s:s + seq_len]))

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        x, y = self.chunks[i]
        return torch.tensor(x), torch.tensor(y)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="world_model_soilcond.pt")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "| n_features:", N_FEATURES)

    n_episodes = 150
    ep_list = []
    for seed in range(n_episodes):
        ep_list.append(gen_episode(seed))

    all_seq = [f for f, t in ep_list]
    arr = np.concatenate(all_seq, axis=0)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std[np.isclose(std, 0)] = 1.0

    def norm_f(f):
        return (f - mean) / std
    def norm_t(t):
        # targets are [swc, dep, stress, biomass] = feature idx [0,1,5,4]
        return (t - mean[[0, 1, 5, 4]]) / std[[0, 1, 5, 4]]

    n_val = max(1, int(n_episodes * 0.2))
    val_norm = [(norm_f(f), norm_t(t)) for f, t in ep_list[-n_val:]]
    train_norm = [(norm_f(f), norm_t(t)) for f, t in ep_list[:-n_val]]

    train_ds = SeqDataset([f for f, t in train_norm], [t for f, t in train_norm], args.seq_len)
    val_ds = SeqDataset([f for f, t in val_norm], [t for f, t in val_norm], args.seq_len)
    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=0)
    print(f"train {len(train_ds)} chunks, val {len(val_ds)} chunks")

    torch.manual_seed(args.seed)
    model = WorldModelGRU(args.hidden, 2, n_features=N_FEATURES, n_target=N_TARGET).to(device)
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
                        "layers": 2, "seq_len": args.seq_len, "n_features": N_FEATURES, "n_target": N_TARGET},
                       os.path.join(RESULTS_DIR, args.out))
    print(f"best val loss: {best_val:.6f}")
    print(f"saved: {os.path.join(RESULTS_DIR, args.out)}")


if __name__ == "__main__":
    main()
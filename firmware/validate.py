"""Validate the int8 port vs fp32 PyTorch and pick a realistic demo state from a real simulated episode."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/Users/apple/Documents/code/python/pytorch-research/agriworld")

from sim.models import MAIZE, LOAM, Field, Zone
from sim.harness import run_episode
from sim.policies import NoIrrigation, StageAwareThreshold
from world.model import WorldModelGRU

CKPT = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results/world_model.pt"
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
mean = np.asarray(ck["norm"][0], dtype=np.float32)
std = np.asarray(ck["norm"][1], dtype=np.float32)
model = WorldModelGRU(ck["hidden"], ck["layers"])
model.load_state_dict(ck["model"])
model.eval()

TGT_IDX = [0, 1, 5, 4]
tgt_mean = mean[TGT_IDX]
tgt_std = std[TGT_IDX]

field = Field([Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)], latitude_deg=9.0, planting_doy=90, season_length=180)


def model_step(state, wd, irr):
    """state=[swc,dep,gdd,stage,biomass,stress], returns next-day [swc,dep,stress,biomass]"""
    feat = np.array([state[0], state[1], state[2], state[3], state[4], state[5],
                     wd["t_min"], wd["t_max"], wd["rain_mm"], wd["eto_mm"], irr], dtype=np.float32)
    xf = (feat - mean) / std
    with torch.no_grad():
        pred_n, _ = model.step(torch.tensor(xf[None, :]), None)
    pred = pred_n.numpy()[0] * tgt_std + tgt_mean
    pred[3] += state[4]
    pred[0] = min(0.30, max(0.12, pred[0]))
    pred[1] = max(0.0, pred[1])
    pred[2] = min(1.0, max(0.0, pred[2]))
    pred[3] = max(0.0, pred[3])
    return pred


# Real episode, pick day 90, check day-ahead prediction vs actual
ep = run_episode(field, weather_seed=3, policy=StageAwareThreshold())
h = ep.history[90]["z1"]  # state at dap 90
wd = ep.weather.days[90]
state = [h.swc_frac, h.depletion_mm, h.gdd, h.stage_frac, h.biomass_kg_ha, h.stress_factor]
actual = ep.history[91]["z1"]
print("day-90 state:", {k: round(float(getattr(h, k)), 3) for k in
      ["swc_frac", "depletion_mm", "gdd", "stage_frac", "biomass_kg_ha", "stress_factor"]})
print("weather:", wd)
print("actual next-day: swc=%.4f dep=%.1f stress=%.3f biomass=%.0f" %
      (actual.swc_frac, actual.depletion_mm, actual.stress_factor, actual.biomass_kg_ha))
for irr in [0.0, 10.0, 20.0, 40.0]:
    p = model_step(state, wd, irr)
    print(f"pred irr={irr:4.0f}: swc={p[0]:.4f} dep={p[1]:.1f} stress={p[2]:.3f} biomass={p[3]:.0f}")

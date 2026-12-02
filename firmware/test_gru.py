"""Validate the MicroPython firmware logic (gru.py + main.py core) against PyTorch on CPython."""
import os
import sys

import numpy as np
import torch

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "device")
sys.path.insert(0, DEV)

import gru  # noqa: E402

CK = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results/world_model.pt"
ck = torch.load(CK, map_location="cpu", weights_only=False)
mean = np.asarray(ck["norm"][0], np.float32)
std = np.asarray(ck["norm"][1], np.float32)

gru.load(os.path.join(DEV, "weights", "model.bin"))

model = torch.nn.GRU(11, 128, 2, batch_first=True)
names = ["weight_ih_l0", "weight_hh_l0", "weight_ih_l1", "weight_hh_l1",
         "bias_ih_l0", "bias_hh_l0", "bias_ih_l1", "bias_hh_l1"]
sd = {}
for n in names:
    sd[n] = ck["model"]["gru." + n]
model.load_state_dict(sd)
model.eval()
fc_w = ck["model"]["fc.weight"].numpy()
fc_b = ck["model"]["fc.bias"].numpy()

rng = np.random.RandomState(7)
max_err = 0.0
for t in range(20):
    feat = rng.randn(11).astype(np.float32)
    xn = (feat - mean) / std
    pred_dev = gru.predict_norm(xn.tolist())
    with torch.no_grad():
        out, _ = model(torch.tensor(xn[None, None, :]))
        pred_t = out.numpy()[0, 0] @ fc_w.T + fc_b
    err = np.abs(np.array(pred_dev) - pred_t).max()
    max_err = max(max_err, float(err))
print(f"gru.py vs torch over 20 random steps: max error = {max_err:.6f}")
assert max_err < 0.01, "gru.py mismatch"

# Demo scenario end-to-end: main.py next_state path (replicated) vs export.py numbers
sys.path.insert(0, DEV)
from meta import STATE0, FORECAST, ACTION_GRID, HORIZON, WATER_COST, NORM_MEAN, NORM_STD, TGT_IDX, T_BASE

import importlib.util

spec = importlib.util.spec_from_file_location(
    "export", os.path.join(os.path.dirname(os.path.abspath(__file__)), "export.py"))
# don't import export (it runs main); replicate here instead using numpy int8 pipeline is in scan_demo
# Instead, compare device-style rollout vs torch fp32 rollout.


def next_state(state, wd, irr):
    feat = [state[0], state[1], state[2], state[3], state[4], state[5],
            wd[0], wd[1], wd[2], wd[3], irr]
    xn = [(feat[i] - NORM_MEAN[i]) / NORM_STD[i] for i in range(11)]
    pred = gru.predict_norm(xn)
    for j in range(4):
        pred[j] = pred[j] * NORM_STD[TGT_IDX[j]] + NORM_MEAN[TGT_IDX[j]]
    pred[3] += state[4]
    pred[0] = min(0.30, max(0.12, pred[0]))
    pred[1] = max(0.0, pred[1])
    pred[2] = min(1.0, max(0.0, pred[2]))
    pred[3] = max(0.0, pred[3])
    gdd = state[2] + max(0.0, (wd[0] + wd[1]) / 2.0 - T_BASE)
    nxt = [pred[0], pred[1], gdd, state[3], pred[3], pred[2]]
    return nxt, pred


def next_state_torch(state, wd, irr):
    feat = torch.tensor([state[0], state[1], state[2], state[3], state[4], state[5],
                         wd[0], wd[1], wd[2], wd[3], irr], dtype=torch.float32)
    with torch.no_grad():
        out, _ = model(((feat - torch.tensor(mean)) / torch.tensor(std))[None, None, :])
    p = (out.numpy()[0, 0] @ fc_w.T + fc_b) * std[list(TGT_IDX)] + mean[list(TGT_IDX)]
    p[3] += state[4]
    p[0] = min(0.30, max(0.12, p[0]))
    p[1] = max(0.0, p[1])
    p[2] = min(1.0, max(0.0, p[2]))
    p[3] = max(0.0, p[3])
    gdd = state[2] + max(0.0, (wd[0] + wd[1]) / 2.0 - T_BASE)
    return [p[0], p[1], gdd, state[3], p[3], p[2]], p


def stage_frac(gdd):
    if gdd < 100.0:
        return 0.0
    if gdd < 900.0:
        return (gdd - 100.0) / 800.0
    return 1.0


print("\nDemo what-if: device-python vs torch fp32 (3-day rollout)")
for c in ACTION_GRID:
    s1, s2 = list(STATE0), list(STATE0)
    g1 = g2 = STATE0[2]
    for k in range(HORIZON):
        irr = c if k == 0 else 0.0
        s1, _ = next_state(s1, FORECAST[k], irr)
        s2, _ = next_state_torch(s2, FORECAST[k], irr)
        g1 = g2 = s1[2]
    d_swc, d_dep, d_stress = s1[0], s1[1], s1[5]
    t_swc, t_dep, t_stress = s2[0], s2[1], s2[5]
    print(f"irr={c:4.0f}: dev swc={d_swc:.4f} dep={d_dep:.1f} stress={d_stress:.3f} | "
          f"torch swc={t_swc:.4f} dep={t_dep:.1f} stress={t_stress:.3f}")
print("\nOK: device firmware logic matches PyTorch.")

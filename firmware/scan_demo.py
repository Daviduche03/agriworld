"""Scan episodes for a demo day where the model's planner recommends watering."""
import sys

import numpy as np
import torch

sys.path.insert(0, "/Users/apple/Documents/code/python/pytorch-research/agriworld")
from sim.models import MAIZE, LOAM, Field, Zone
from sim.harness import run_episode
from sim.policies import NoIrrigation, StageAwareThreshold
from world.model import WorldModelGRU

CK = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results/world_model.pt"
ck = torch.load(CK, map_location="cpu", weights_only=False)
mean = np.asarray(ck["norm"][0], np.float32)
std = np.asarray(ck["norm"][1], np.float32)
TGT = [0, 1, 5, 4]
tm = mean[TGT]
ts = std[TGT]
HIDDEN = 128
LAYERS = 2

sd = ck["model"]
W = {}
for n in ["weight_ih_l0", "weight_hh_l0", "weight_ih_l1", "weight_hh_l1"]:
    w = sd["gru." + n].numpy()
    s = np.max(np.abs(w), axis=1, keepdims=True) / 127.0
    s = np.where(s < 1e-12, 1.0, s)
    W[n] = (np.clip(np.rint(w / s), -128, 127).astype(np.int8), s[:, 0])
bih = [sd["gru.bias_ih_l0"].numpy(), sd["gru.bias_hh_l0"].numpy(),
       sd["gru.bias_ih_l1"].numpy(), sd["gru.bias_hh_l1"].numpy()]
fc_w = sd["fc.weight"].numpy()
fc_b = sd["fc.bias"].numpy()
for i, n in enumerate(["weight_ih_l0", "weight_hh_l0", "weight_ih_l1", "weight_hh_l1"]):
    w = W[n][0]
    s = np.max(np.abs(sd["gru." + n].numpy()), axis=1) / 127.0
    W[n] = (w, s)


def batch_gru_step(x, h, wih, whh, bih_, bhh_, s_ih, s_hh):
    """x [B,F], h [B,H]. Returns h [B,H]."""
    B, H = h.shape
    gx = (x @ wih.T)  # [B,3H]
    gx = gx * s_ih[None, :] + bih_[None, :]
    gh = (h @ whh.T)  # [B,3H]
    gh = gh * s_hh[None, :] + bhh_[None, :]
    a = gx + gh
    r = 1.0 / (1.0 + np.exp(-a[:, :H]))
    z = 1.0 / (1.0 + np.exp(-a[:, H:2 * H]))
    n = np.tanh(gx[:, 2 * H:] + r * gh[:, 2 * H:])
    return (1.0 - z) * n + z * h


def rollout_batch(states, feats):
    """feats: [B, T, 11] raw (unnormalized) features. Returns stress_sum [B] and final state [B,4]."""
    B = feats.shape[0]
    xf = (feats - mean[None, None, :]) / std[None, None, :]
    h1 = np.zeros((B, HIDDEN), np.float32)
    h2 = np.zeros((B, HIDDEN), np.float32)
    stress = np.zeros(B, np.float32)
    cur = states.copy()
    for k in range(feats.shape[1]):
        h1 = batch_gru_step(xf[:, k], h1, W["weight_ih_l0"][0], W["weight_hh_l0"][0],
                            bih[0], bih[1], W["weight_ih_l0"][1], W["weight_hh_l0"][1])
        h2 = batch_gru_step(h1, h2, W["weight_ih_l1"][0], W["weight_hh_l1"][0],
                            bih[2], bih[3], W["weight_ih_l1"][1], W["weight_hh_l1"][1])
        pred = (h2 @ fc_w.T + fc_b) * ts + tm
        pred[:, 3] += cur[:, 4]
        pred[:, 0] = np.clip(pred[:, 0], 0.12, 0.30)
        pred[:, 1] = np.clip(pred[:, 1], 0.0, None)
        pred[:, 2] = np.clip(pred[:, 2], 0.0, 1.0)
        pred[:, 3] = np.clip(pred[:, 3], 0.0, None)
        stress += pred[:, 2]
        cur[:, 0] = pred[:, 0]
        cur[:, 1] = pred[:, 1]
        cur[:, 2] = pred[:, 2]
        cur[:, 3] = pred[:, 3]
        cur[:, 4] = pred[:, 3]
        cur[:, 5] = pred[:, 2]
    return stress, cur


field = Field([Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)], latitude_deg=9.0, planting_doy=90, season_length=180)
policies = {0: NoIrrigation(), 3: StageAwareThreshold()}
H = 6
grid = np.array([0.0, 10.0, 20.0, 30.0])
rng = np.random.RandomState(0)
hits = []
for seed in range(50):
    for pn, pol in policies.items():
        ep = run_episode(field, weather_seed=seed, policy=pol)
        for d in range(70, 140):
            z = ep.history[d]["z1"]
            if z.gdd < 300:
                continue
            base = np.array([[z.swc_frac, z.depletion_mm, z.gdd, z.stage_frac, z.biomass_kg_ha, z.stress_factor]] * 40, np.float32)
            mats = grid[rng.randint(4, size=(40, H))]
            feats = np.zeros((40, H, 11), np.float32)
            for k in range(H):
                wd = ep.weather.days[d + k]
                feats[:, k, 6:10] = [wd["t_min"], wd["t_max"], wd["rain_mm"], wd["eto_mm"]]
                feats[:, k, 10] = mats[:, k]
            stress, _ = rollout_batch(base, feats)
            best = int(np.argmax(-stress))
            rec = float(mats[best, 0])
            zfeats = np.zeros((1, H, 11), np.float32)
            for k in range(H):
                wd = ep.weather.days[d + k]
                zfeats[0, k, 6:10] = [wd["t_min"], wd["t_max"], wd["rain_mm"], wd["eto_mm"]]
                zfeats[0, k, 10] = 0.0
            st0, _ = rollout_batch(base[:1], zfeats)
            st0 = float(st0[0])
            stR = float(stress[best])
            if rec >= 10 and st0 - stR > 0.02:
                hits.append((seed, pn, d, z, st0, stR, rec))
                break
    if len(hits) >= 20:
        break
print("hits:", len(hits))
for h in hits[:20]:
    z = h[3]
    wd = ep.weather.days[h[2]]
    print(f"seed={h[0]} pol={h[1]} d={h[2]} swc={z.swc_frac:.3f} dep={z.depletion_mm:.0f} gdd={z.gdd:.0f} "
          f"stage={z.stage_frac:.2f} bio={z.biomass_kg_ha:.0f} stress={z.stress_factor:.3f} "
          f"rain={wd['rain_mm']:.1f} eto={wd['eto_mm']:.1f} -> rec={h[6]:.0f} st0={h[4]:.3f} stR={h[5]:.3f}")

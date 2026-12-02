import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Abbreviations used in this file:
#   fc  : field capacity (soil's upper water limit)
#   wp  : wilting point (soil's lower water limit; plant can't extract below it)
#   swc / swc_frac : soil water content fraction
#   taw : Total Available Water (water the soil can hold for the crop, mm)
#   gdd : Growing Degree Days (cumulative heat)
#   depletion_mm : water used up from the soil
# See sim/models.py for full definitions.

from sim.models import MAIZE, LOAM, Field, Zone
from sim.policies import MoistureThreshold, NoIrrigation
from sim.harness import run_episode
from world.dataset import episode_to_arrays, normalize_features, unnormalize_targets, N_STATE, N_WEATHER, N_ACTION, N_TARGET, TARGET_INDICES
from world.model import WorldModelGRU

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
TARGET_NAMES = ["swc_frac", "depletion_mm", "stress_factor", "biomass_kg_ha"]


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = WorldModelGRU(ckpt["hidden"], ckpt["layers"],
                          n_features=ckpt.get("n_features", 11), n_target=ckpt.get("n_target", 4))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def _norm_state(vec, mean, std):
    """Normalize a vector of arbitrary length using the matching leading columns of mean/std."""
    v = np.asarray(vec, dtype=np.float32)
    if v.ndim == 1:
        return (v - mean[:len(v)]) / std[:len(v)]
    return (v - mean[:v.shape[1]]) / std[:v.shape[1]]


def _norm_target_state(pred_state, mean, std):
    """Normalize the 4-element predicted state [swc, dep, stress, biomass] using
    the correct feature indices (TARGET_INDICES)."""
    v = np.asarray(pred_state, dtype=np.float32)
    return (v - mean[TARGET_INDICES]) / std[TARGET_INDICES]


def _clamp_state(vec, zone):
    """Enforce physical bounds on a predicted state vector (physical units).
    Targets: [swc_frac, depletion_mm, stress_factor, biomass_kg_ha]."""
    v = vec.copy()
    fc, wp = zone.soil.fc, zone.soil.wp
    v[0] = max(wp, min(fc, v[0]))       # swc_frac
    v[1] = max(0.0, v[1])                # depletion_mm
    v[2] = max(0.0, min(1.0, v[2]))      # stress_factor
    v[3] = max(0.0, v[3])                # biomass_kg_ha
    return v


@torch.no_grad()
def rollout(model, ckpt, episode, zone_name, horizon, device, burn_in=16):
    """Autoregressive multi-day rollout from a burn-in window.

    The model predicts [swc, depletion, stress, biomass]; gdd and stage_frac are
    deterministic functions of temperature/calendar, taken from the episode.
    Returns predicted trajectory [horizon, 4] in physical units.
    """
    zone = episode.field.zones[0]
    mean, std = ckpt["norm"]
    feat, tgt = episode_to_arrays(episode, zone_name)
    T = len(feat)
    start = max(1, min(burn_in, T - horizon - 1))

    # Warm up hidden state with the burn-in window (using observed features).
    hidden = None
    for t in range(start):
        feat_t = feat[t][None, :]
        if ckpt.get("n_features", 11) > 11:
            fc, wp = zone.soil.fc, zone.soil.wp
            taw_full = (fc - wp) * zone.soil.depth_m * 1000.0
            feat_t = np.concatenate([feat_t, np.array([[fc, wp, taw_full]], dtype=np.float32)], axis=1)
        x_step = _norm_state(feat_t, mean, std)
        x_step = torch.tensor(x_step, dtype=torch.float32).to(device)
        _, hidden = model.step(x_step, hidden)

    # Predicted state vector (4 targets) in normalized space, initialized from observed.
    base_state = feat[start]
    pred_state_norm = _norm_target_state([
        base_state[0], base_state[1], base_state[5], base_state[4],
    ], mean, std)

    preds = []
    for k in range(horizon):
        if start + k < T:
            # Reconstruct full feature vector:
            # [swc, dep, gdd, stage, biomass, stress] + weather/action
            gdd = feat[start + k][2]
            stage = feat[start + k][3]
            full_state = np.concatenate([
                pred_state_norm[:2],          # swc, dep
                _norm_state([gdd, stage], mean, std)[:2],  # gdd, stage
                pred_state_norm[3:4],          # biomass
                pred_state_norm[2:3],          # stress
            ]).astype(np.float32)
            nxt_feat = np.concatenate([full_state, feat[start + k][N_STATE:]])
            if ckpt.get("n_features", 11) > 11:
                # append soil-conditioning features (fc, wp, taw)
                fc, wp = zone.soil.fc, zone.soil.wp
                taw_full = (fc - wp) * zone.soil.depth_m * 1000.0
                nxt_feat = np.concatenate([nxt_feat, np.array([fc, wp, taw_full], dtype=np.float32)])
            x_step = torch.tensor(nxt_feat[None, :], dtype=torch.float32).to(device)
            pred_norm, hidden = model.step(x_step, hidden)
            pred_phys = unnormalize_targets(pred_norm.cpu().numpy()[0], mean, std)
            pred_phys = _clamp_state(pred_phys, zone)
            preds.append(pred_phys)
            # feed predicted state back as next state
            pred_state_norm = pred_norm.cpu().numpy()[0]
    return np.array(preds)


def next_step_metrics(model, ckpt, field, seeds, device):
    print("=== Next-step prediction vs persistence (physical MAE) ===")
    n = N_TARGET
    model_err = np.zeros(n)
    persist_err = np.zeros(n)
    count = 0
    for seed in range(seeds):
        ep = run_episode(field, seed, MoistureThreshold())
        feat, tgt = episode_to_arrays(ep, "z1")
        mean, std = ckpt["norm"]
        # feat already has T-1 rows (last day dropped); outputs align with T-1 targets
        x = torch.tensor(normalize_features(feat, mean, std), dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x)[0].cpu().numpy()
        pred = unnormalize_targets(out, mean, std)
        err = np.abs(pred - tgt)
        persist = np.abs(tgt[1:] - tgt[:-1])
        model_err += err[1:].mean(axis=0)
        persist_err += persist.mean(axis=0)
        count += 1
    model_err /= count
    persist_err /= count
    for i, name in enumerate(TARGET_NAMES):
        tag = "BETTER" if model_err[i] < persist_err[i] else "worse"
        print(f"  {name:<14} model MAE={model_err[i]:.4f}  persistence MAE={persist_err[i]:.4f}  [{tag}]")


def rollout_metrics(model, ckpt, field, seeds, horizons, device):
    print("\n=== Multi-day rollout error (physical MAE) ===")
    mean, std = ckpt["norm"]
    for h in horizons:
        errs = np.zeros(N_TARGET)
        count = 0
        for seed in range(seeds):
            ep = run_episode(field, seed, MoistureThreshold())
            feat, tgt = episode_to_arrays(ep, "z1")
            preds = rollout(model, ckpt, ep, "z1", h, device)
            if len(preds) < h:
                continue
            # preds[k] predicts state at day (start+k+1); tgt[start+k] = state at day (start+k+1)
            start = max(1, min(16, len(feat) - h - 1))
            actual = tgt[start:start + h]
            errs += np.abs(preds[:h] - actual).mean(axis=0)
            count += 1
        errs /= max(1, count)
        print(f"  horizon {h:3d}d  " + "  ".join(f"{TARGET_NAMES[i]}={errs[i]:.4f}" for i in range(N_TARGET)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="world_model_gru.pt")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--horizons", type=str, default="7,14,30")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model, ckpt = load_model(os.path.join(RESULTS_DIR, args.ckpt))
    model.to(device)

    field = Field([Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)], latitude_deg=9.0, planting_doy=90, season_length=180)

    horizons = [int(x) for x in args.horizons.split(",")]
    next_step_metrics(model, ckpt, field, args.seeds, device)
    rollout_metrics(model, ckpt, field, args.seeds, horizons, device)


if __name__ == "__main__":
    main()
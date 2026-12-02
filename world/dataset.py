import numpy as np
import torch
from torch.utils.data import Dataset

from sim.harness import run_episode

# Abbreviations used in this file:
#   swc / swc_frac : soil water content fraction (0 at wilting point, 1 at field capacity)
#   depletion_mm   : water used up from the soil (mm)
#   gdd            : Growing Degree Days (cumulative heat)
#   eto            : reference evapotranspiration (mm/day)
# See sim/models.py and sim/simulator.py (ZoneState) for full definitions.

# The vector the world model sees as input. Order matters — it must match the
# model's expectations everywhere (training, rollout, planner).
#
# STATE (6):   [swc_frac, depletion_mm, gdd, stage_frac, biomass_kg_ha, stress_factor]
# WEATHER (4): [t_min, t_max, rain_mm, eto_mm]
# ACTION (1):  [irrigation_mm]
# TOTAL = 11 features per timestep.
#
# The model predicts the *next day's* state for the 4 targets:
#   [swc_frac, depletion_mm, stress_factor, biomass_kg_ha]
STATE_FEATURES = ["swc_frac", "depletion_mm", "gdd", "stage_frac", "biomass_kg_ha", "stress_factor"]
WEATHER_FEATURES = ["tmin", "tmax", "rain", "eto"]
ACTION_FEATURES = ["irrigation_mm"]
TARGET_FEATURES = ["swc_frac", "depletion_mm", "stress_factor", "biomass_kg_ha"]

N_STATE = len(STATE_FEATURES)
N_WEATHER = len(WEATHER_FEATURES)
N_ACTION = len(ACTION_FEATURES)
N_TARGET = len(TARGET_FEATURES)
N_FEATURES = N_STATE + N_WEATHER + N_ACTION

FEATURE_NAMES = STATE_FEATURES + WEATHER_FEATURES + ACTION_FEATURES
TARGET_NAMES = TARGET_FEATURES


def episode_to_arrays(episode, zone_name):
    """Return (features [T, F], targets [T, TGT]) for one zone of an episode.

    features[t] = state at day t + weather/action applied at day t
    targets[t]  = state at day t+1 (the next-day state to predict)
    """
    seq = []
    tgt = []
    for i, day in enumerate(episode.history):
        zs = day[zone_name]
        feat = [
            zs.swc_frac,
            zs.depletion_mm,
            zs.gdd,
            zs.stage_frac,
            zs.biomass_kg_ha,
            zs.stress_factor,
            episode.weather.days[i]["t_min"],
            episode.weather.days[i]["t_max"],
            episode.weather.days[i]["rain_mm"],
            episode.weather.days[i]["eto_mm"],
            zs.irrigation_used_mm,
        ]
        seq.append(feat)
        if i + 1 < len(episode.history):
            nxt = episode.history[i + 1][zone_name]
            tgt.append([
                nxt.swc_frac,
                nxt.depletion_mm,
                nxt.stress_factor,
                nxt.biomass_kg_ha,
            ])
    return np.array(seq[:-1], dtype=np.float32), np.array(tgt, dtype=np.float32)


class SequenceDataset(Dataset):
    """Samples contiguous chunks of `seq_len` timesteps.

    Each chunk: x = [seq_len, F] features, y = [seq_len, TGT] next-day targets
    (aligned so model output at position t predicts the state one day ahead).
    """

    def __init__(self, seq_features, seq_targets, seq_len=32):
        self.seq_len = seq_len
        self.chunks = []
        for feat, tgt in zip(seq_features, seq_targets):
            T = len(feat)
            for start in range(0, T - seq_len + 1, seq_len):
                end = start + seq_len
                self.chunks.append((feat[start:end], tgt[start:end]))

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        x, y = self.chunks[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def build_normalizer(all_seq):
    arr = np.concatenate(all_seq, axis=0)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std[np.isclose(std, 0)] = 1.0
    return mean, std


def normalize_features(seq, mean, std):
    return (seq - mean) / std


TARGET_INDICES = [0, 1, 5, 4]  # swc_frac, depletion_mm, biomass, stress -> targets [swc, dep, stress, biomass]


def normalize_targets(tgt, mean, std):
    tgt_mean = mean[TARGET_INDICES]
    tgt_std = std[TARGET_INDICES]
    return (tgt - tgt_mean) / tgt_std


def unnormalize_targets(norm_tgt, mean, std):
    tgt_std = std[TARGET_INDICES]
    tgt_mean = mean[TARGET_INDICES]
    return norm_tgt * tgt_std + tgt_mean


def build_episodes_dataset(field, zone_name, seeds, seq_len=32, val_fraction=0.2, policy=None):
    """Generate episodes, split by season into train/val, return (train_Dataset, val_Dataset, norm).

    policy may be a single Policy, or a callable seed -> Policy for per-episode diversity.
    """
    ep_list = []
    for seed in seeds:
        p = policy(seed) if callable(policy) else policy
        ep = run_episode(field, seed, p)
        feat, tgt = episode_to_arrays(ep, zone_name)
        ep_list.append((feat, tgt))

    all_seq = [f for f, t in ep_list]
    mean, std = build_normalizer(all_seq)

    n_val = max(1, int(len(ep_list) * val_fraction))
    val_eps = ep_list[-n_val:]
    train_eps = ep_list[:-n_val]

    train_norm = [(normalize_features(f, mean, std), normalize_targets(t, mean, std)) for f, t in train_eps]
    val_norm = [(normalize_features(f, mean, std), normalize_targets(t, mean, std)) for f, t in val_eps]

    return (
        SequenceDataset([f for f, t in train_norm], [t for f, t in train_norm], seq_len),
        SequenceDataset([f for f, t in val_norm], [t for f, t in val_norm], seq_len),
        (mean, std),
    )
import numpy as np

import torch

from sim.policies import Policy
from world.dataset import N_STATE, N_WEATHER, N_ACTION, TARGET_INDICES


def _norm_any(vec, mean, std):
    v = np.asarray(vec, dtype=np.float32)
    if v.ndim == 1:
        return (v - mean[:len(v)]) / std[:len(v)]
    return (v - mean[:v.shape[1]]) / std[:v.shape[1]]


def _unnorm_target(vec, mean, std):
    v = np.asarray(vec, dtype=np.float32)
    return v * std[TARGET_INDICES] + mean[TARGET_INDICES]


def _unnorm_target_t(tensor, mean_t, std_t):
    return tensor * std_t[TARGET_INDICES] + mean_t[TARGET_INDICES]


class WorldModelPlanner(Policy):
    """The decision-maker. Each day it imagines many possible irrigation
    schedules, rolls each through the learned world model, and does the one
    that minimizes predicted crop stress (per unit of water).

    This is model-predictive control (MPC): it is NOT a trained network, just
    search logic. The learned intelligence lives in the `model` (the GRU world
    model) it rolls out.

    Key terms:
      horizon       : how many days ahead to look when planning.
      n_candidates  : how many random schedules to try each day.
      action_grid   : the possible per-day irrigation amounts (mm) to sample.
      water_cost    : penalty per mm of water (trades off stress vs. water use).
      budget_mm     : optional hard seasonal water budget (0 = none).
    """

    def __init__(self, model, ckpt, device="cpu",
                 horizon=10, n_candidates=40, action_grid=(0.0, 10.0, 20.0, 30.0),
                 water_cost=0.0, seed=0, budget_mm=None):
        self.model = model
        self.ckpt = ckpt
        self.mean, self.std = ckpt["norm"]
        self.device = device
        self.horizon = horizon
        self.n_candidates = n_candidates
        self.action_grid = list(action_grid)
        self.water_cost = water_cost
        self.rng = np.random.RandomState(seed)
        self.weather = None
        self.budget_mm = budget_mm
        self.budget_remaining = budget_mm
        self.n_features = ckpt.get("n_features", 11)
        self.n_target = ckpt.get("n_target", 4)

    def set_weather(self, weather):
        # tell the planner the season's weather so it can look ahead
        self.weather = weather

    def reset(self):
        # restart the season's water budget
        self.budget_remaining = self.budget_mm

    def _rollout_batch(self, start_states, gdd, stage, weather_list, action_matrix):
        """Roll H steps for a batch of candidate schedules.

        start_states: [B, 4] physical [swc, dep, stress, biomass]
        gdd, stage: length-H deterministic growth arrays
        weather_list: length-H weather dicts
        action_matrix: [B, H] irrigation amounts
        Returns predicted final state [B, 4] (physical).
        """
        B = action_matrix.shape[0]
        H = action_matrix.shape[1]
        device = self.device
        mean, std = self.mean, self.std

        # Pre-dimension state in physical, updated in place.
        state = torch.tensor(start_states, dtype=torch.float32, device=device)  # [B,4]
        stress_sum = torch.zeros(B, dtype=torch.float32, device=device)
        hidden = None
        for k in range(H):
            # gdd, stage are scalars (same for all candidates since deterministic)
            gdd_k = torch.full((B, 1), gdd[k], dtype=torch.float32, device=device)
            stage_k = torch.full((B, 1), stage[k], dtype=torch.float32, device=device)
            wd = weather_list[k]
            weather_col = torch.tensor(
                [[wd["t_min"], wd["t_max"], wd["rain_mm"], wd["eto_mm"]]], dtype=torch.float32, device=device
            ).expand(B, -1)
            action_k = torch.tensor(action_matrix[:, k:k + 1], dtype=torch.float32, device=device)
            # full feature: [swc, dep, gdd, stage, biomass, stress, weather..., action, (soil...)]
            parts = [
                state[:, 0:1], state[:, 1:2],   # swc, dep
                gdd_k, stage_k,                  # gdd, stage
                state[:, 3:4],                   # biomass
                state[:, 2:3],                   # stress
                weather_col,
                action_k,
            ]
            if self.n_features > 11:
                # append soil-conditioning features (fc, wp, taw) for soil-conditioned model
                fc, wp = self._zone.soil.fc, self._zone.soil.wp
                taw_full = (fc - wp) * self._zone.soil.depth_m * 1000.0
                soil_col = torch.tensor([[fc, wp, taw_full]], dtype=torch.float32, device=device).expand(B, -1)
                parts.append(soil_col)
            feat = torch.cat(parts, dim=1)
            feat = (feat - torch.tensor(mean, dtype=torch.float32, device=device)) / torch.tensor(std, dtype=torch.float32, device=device)
            pred_norm, hidden = self.model.step(feat, hidden)
            state = _unnorm_target_t(
                pred_norm,
                mean_t=torch.tensor(mean, dtype=torch.float32, device=device),
                std_t=torch.tensor(std, dtype=torch.float32, device=device),
            )
            # clamp
            fc, wp = self._zone.soil.fc, self._zone.soil.wp
            state[:, 0] = torch.clamp(state[:, 0], wp, fc)
            state[:, 1] = torch.clamp_min(state[:, 1], 0.0)
            state[:, 2] = torch.clamp(state[:, 2], 0.0, 1.0)
            state[:, 3] = torch.clamp_min(state[:, 3], 0.0)
            stress_sum += state[:, 2]
            if hidden is not None:
                hidden = hidden.detach()
        return state.detach().cpu().numpy(), stress_sum.detach().cpu().numpy()

    def act(self, zone_state, day, doy, field):
        """Decide how much water to apply to each zone today.

        zone_state : the current observed state dict for each zone.
        Steps per zone: (1) read current swc/depletion/stress/biomass,
        (2) precompute deterministic growth (gdd, stage) over the horizon,
        (3) sample many candidate irrigation schedules, roll each through the
        world model, (4) pick the one minimizing predicted stress, execute its
        first action today.
        """
        self.model.eval()
        self._zone = field.zones[0]
        crop = self._zone.crop
        out = {}
        for name, zs in zone_state.items():
            start_state = np.array([zs["swc"], zs["depletion"], zs["stress"], zs["biomass"]], dtype=np.float32)

            gdd0 = zs["gdd"]
            gdd_traj = []
            stage_traj = []
            h = min(self.horizon, len(self.weather.days) - day)
            for k in range(h):
                wd = self.weather.days[day + k]
                gdd0 += max(0.0, (wd["t_min"] + wd["t_max"]) / 2.0 - crop.t_base)
                stage, _ = self._stage_for_gdd(crop, gdd0)
                gdd_traj.append(gdd0)
                stage_traj.append(1.0 if stage == "ripening" else self._stage_frac(crop, gdd0))
            gdd_traj = np.array(gdd_traj)
            stage_traj = np.array(stage_traj, dtype=np.float32)
            weather_list = [self.weather.days[day + k] for k in range(h)]

            # sample candidate action matrices [B, H]
            B = self.n_candidates
            action_matrix = np.array([[self.action_grid[i] for i in self.rng.randint(len(self.action_grid), size=h)] for _ in range(B)], dtype=np.float32)
            start_states = np.tile(start_state, (B, 1))
            finals, stress_sum = self._rollout_batch(start_states, gdd_traj, stage_traj, weather_list, action_matrix)
            water_used = action_matrix.sum(axis=1)
            # Objective: minimize predicted water stress over the horizon
            # (stress is the reliably-predicted signal). Lower stress = better.
            scores = -stress_sum - self.water_cost * water_used
            if self.budget_remaining is not None:
                # hard budget: a schedule is only feasible if its total water
                # (this window) stays within the remaining seasonal budget.
                scores = np.where(water_used <= self.budget_remaining + 1e-9, scores, -1e18)
            best = int(np.argmax(scores))
            chosen = float(action_matrix[best, 0])
            if self.budget_remaining is not None and self.budget_remaining <= 1e-9:
                chosen = 0.0  # budget exhausted — no water available
            out[name] = chosen
            if self.budget_remaining is not None:
                self.budget_remaining -= chosen
                self.budget_remaining = max(0.0, self.budget_remaining)
        return out

    def _stage_for_gdd(self, crop, gdd):
        em = crop.gdd_emergence
        sil = crop.gdd_silking
        mat = crop.gdd_maturity
        if gdd < em:
            return "emergence", 0.0
        if gdd < sil:
            return "vegetative", (gdd - em) / (sil - em)
        if gdd < sil + 0.25 * (mat - sil):
            return "flowering", (gdd - sil) / (0.25 * (mat - sil))
        if gdd < sil + 0.75 * (mat - sil):
            return "grain_fill", (gdd - sil - 0.25 * (mat - sil)) / (0.5 * (mat - sil))
        return "ripening", min(1.0, (gdd - sil - 0.75 * (mat - sil)) / (0.25 * (mat - sil)))

    def _stage_frac(self, crop, gdd):
        return self._stage_for_gdd(crop, gdd)[1]
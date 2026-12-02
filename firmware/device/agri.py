# agri.py -- AgriWorld engine on-device: weather generation, policies, rollouts,
# yield estimation. Everything runs through the learned GRU world model (gru.py).
import math
import random

import gru
from meta import (
    NORM_MEAN,
    NORM_STD,
    TGT_IDX,
    STATE0,
    FC,
    WP,
    TAW_MM,
    RAW_MM,
    T_BASE,
    GDD_EM,
    GDD_SIL,
    GDD_MAT,
)

SEASON_DAYS = 180
PLANTING_DOY = 90
LATITUDE_DEG = 9.0
POTENTIAL_YIELD = 11000.0
KY = (0.4, 1.5, 0.8, 0.25)  # vegetative, flowering, grain_fill, ripening
P_FRACTION = 0.55

STAGE_NAMES = ("emergence", "vegetative", "flowering", "grain_fill", "ripening")


def stage_index(gdd):
    if gdd < GDD_EM:
        return 0
    if gdd < GDD_SIL:
        return 1
    if gdd < GDD_SIL + 0.25 * (GDD_MAT - GDD_SIL):
        return 2
    if gdd < GDD_SIL + 0.75 * (GDD_MAT - GDD_SIL):
        return 3
    return 4


def stage_frac(gdd):
    if gdd < GDD_EM:
        return 0.0
    if gdd < GDD_SIL:
        return (gdd - GDD_EM) / (GDD_SIL - GDD_EM)
    if gdd < GDD_SIL + 0.25 * (GDD_MAT - GDD_SIL):
        return (gdd - GDD_SIL) / (0.25 * (GDD_MAT - GDD_SIL))
    if gdd < GDD_SIL + 0.75 * (GDD_MAT - GDD_SIL):
        return (gdd - GDD_SIL - 0.25 * (GDD_MAT - GDD_SIL)) / (0.5 * (GDD_MAT - GDD_SIL))
    return min(1.0, (gdd - GDD_SIL - 0.75 * (GDD_MAT - GDD_SIL)) / (0.25 * (GDD_MAT - GDD_SIL)))


def clamp(pred):
    if pred[0] < WP:
        pred[0] = WP
    elif pred[0] > FC:
        pred[0] = FC
    if pred[1] < 0.0:
        pred[1] = 0.0
    if pred[2] < 0.0:
        pred[2] = 0.0
    elif pred[2] > 1.0:
        pred[2] = 1.0
    if pred[3] < 0.0:
        pred[3] = 0.0
    return pred


def _gauss(mu, sigma):
    u1 = random.random()
    u2 = random.random()
    if u1 < 1e-12:
        u1 = 1e-12
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return mu + sigma * z


def _eto_mm(t_min, t_max, doy):
    t_mean = (t_min + t_max) / 2.0
    solar_dec = 0.409 * math.sin((2 * math.pi / 365) * doy - 1.39)
    lat = math.radians(LATITUDE_DEG)
    c = -math.tan(lat) * math.tan(solar_dec)
    if c > 1.0:
        c = 1.0
    elif c < -1.0:
        c = -1.0
    omega = math.acos(c)
    dr = 1 + 0.033 * math.cos((2 * math.pi / 365) * doy)
    ra = 24 * 60 / math.pi * 0.0820 * dr * (
        omega * math.sin(lat) * math.sin(solar_dec)
        + math.cos(lat) * math.cos(solar_dec) * math.sin(omega)
    )
    eto = 0.0023 * (t_mean + 17.8) * math.sqrt(max(0.1, max(t_max - t_min, 0.1))) * ra
    return max(0.0, eto)


def gen_weather(seed, n_days, profile="seasonal"):
    """Deterministic synthetic weather. Returns list of (tmin, tmax, rain, eto)."""
    random.seed(seed)
    days = []
    for i in range(n_days):
        doy = (PLANTING_DOY + i - 1) % 365 + 1
        if profile == "seasonal":
            t_mean = 22.0 + 12.0 * math.sin((doy - 200) / 365.0 * 2 * math.pi)
        else:
            t_mean = 22.0
        t_amp = 3.0 + 2.0 * math.sin((doy - 100) / 365.0 * 2 * math.pi)
        t_min = t_mean - t_amp
        t_max = t_mean + t_amp
        if profile == "seasonal":
            rain = max(0.0, _gauss(2.0, 3.0))
            if 150 < doy < 260:
                rain *= 0.6
        elif profile == "drought":
            rain = max(0.0, _gauss(0.2, 0.4))
        elif profile == "intermittent":
            week = (doy // 7) % 2
            rain = _gauss(3.0, 1.5) if week == 0 else max(0.0, _gauss(0.3, 0.4))
        elif profile == "heavy_rain":
            rain = max(0.0, _gauss(8.0, 4.0))
        else:
            rain = max(0.0, _gauss(1.0, 2.0))
        eto = _eto_mm(t_min, t_max, doy)
        days.append((t_min, t_max, rain, eto))
    return days


def next_day(state, wd, irr, h1, h2):
    """Advance one day through the learned model (hidden carried). Returns
    (next_state6, pred4, h1, h2)."""
    feat = [state[0], state[1], state[2], state[3], state[4], state[5],
            wd[0], wd[1], wd[2], wd[3], irr]
    xn = [(feat[i] - NORM_MEAN[i]) / NORM_STD[i] for i in range(11)]
    pred, h1, h2 = gru.step(xn, h1, h2)
    for j in range(4):
        pred[j] = pred[j] * NORM_STD[TGT_IDX[j]] + NORM_MEAN[TGT_IDX[j]]
    pred[3] += state[4]
    clamp(pred)
    gdd = state[2] + max(0.0, (wd[0] + wd[1]) / 2.0 - T_BASE)
    stg = stage_frac(gdd)
    nxt = [pred[0], pred[1], gdd, stg, pred[3], pred[2]]
    return nxt, pred, h1, h2


def estimate_yield(traj):
    """FAO-33 yield-response: per-stage mean deficit (1 - stress) x ky x potential."""
    defs = {1: [], 2: [], 3: [], 4: []}
    for t in traj:
        si = stage_index(t["gdd"])
        if 1 <= si <= 4:
            defs[si].append(1.0 - t["stress"])
    rel = 1.0
    for si in (1, 2, 3, 4):
        d = defs[si]
        if d:
            mean_def = sum(d) / len(d)
            if mean_def > 1.0:
                mean_def = 1.0
            rel *= max(0.0, 1.0 - KY[si - 1] * mean_def)
    return POTENTIAL_YIELD * rel


def rollout(state, weather, irrigation):
    """Roll out a season (or window). irrigation: list of mm per day.
    Returns (trajectory dicts, summary). Hidden carried across days."""
    s = list(state)
    h1 = None
    h2 = None
    traj = []
    water = 0.0
    for i in range(len(weather)):
        irr = irrigation[i] if i < len(irrigation) else 0.0
        if irr < 0.0:
            irr = 0.0
        water += irr
        s, pred, h1, h2 = next_day(s, weather[i], irr, h1, h2)
        traj.append({
            "day": i + 1,
            "irr": round(irr, 1),
            "swc": round(s[0], 4),
            "dep": round(s[1], 1),
            "gdd": round(s[2], 1),
            "stage": STAGE_NAMES[stage_index(s[2])],
            "biomass": round(s[4], 1),
            "stress": round(s[5], 4),
        })
    yield_kg = estimate_yield(traj)
    mean_stress = sum(t["stress"] for t in traj) / max(1, len(traj))
    return traj, {
        "water_mm": round(water, 1),
        "final_biomass": round(s[4], 1),
        "final_stress": round(s[5], 4),
        "mean_stress": round(mean_stress, 4),
        "yield_kg_ha": round(yield_kg, 1),
        "yield_t_ha": round(yield_kg / 1000.0, 3),
        "wue_kg_per_mm": round(yield_kg / max(1.0, water), 2),
    }


def policy_irrigation(policy, state, day, gdd, extra=None):
    """Return irrigation mm for a policy name + kwargs.
    Policies: rainfed, fixed, threshold, rule, constant."""
    if policy == "rainfed":
        return 0.0
    if policy == "fixed":
        mm = (extra or {}).get("mm", 15.0)
        interval = (extra or {}).get("interval", 14)
        return mm if day % interval == 0 else 0.0
    if policy == "threshold":
        thr = (extra or {}).get("threshold", 0.4)
        depth = (extra or {}).get("depth", 30.0)
        return depth if state[0] < thr else 0.0
    if policy == "constant":
        return (extra or {}).get("mm", 10.0)
    if policy == "rule":
        return 25.0 if state[1] > RAW_MM else 0.0
    return 0.0


def evaluate_policy(policy, extra, weather, state=None, with_trajectory=False):
    """Full-season evaluation of one policy through the learned model.
    `rule` policy additionally uses the model's day-ahead depletion prediction.
    Yield is accumulated per growth stage (FAO-33) from predicted daily stress."""
    s = list(state) if state else list(STATE0)
    h1 = None
    h2 = None
    water = 0.0
    stress_sum = 0.0
    defs = {1: [0.0, 0], 2: [0.0, 0], 3: [0.0, 0], 4: [0.0, 0]}
    traj = []
    for day in range(len(weather)):
        irr = policy_irrigation(policy, s, day, s[2], extra)
        if policy == "rule":
            _, pred0, h1t, h2t = next_day(s, weather[day], 0.0, h1, h2)
            h1 = h1t
            h2 = h2t
            irr = 25.0 if pred0[1] > RAW_MM else 0.0
        water += irr
        s, pred, h1, h2 = next_day(s, weather[day], irr, h1, h2)
        stress_sum += s[5]
        si = stage_index(s[2])
        if 1 <= si <= 4:
            defs[si][0] += 1.0 - s[5]
            defs[si][1] += 1
        if with_trajectory:
            traj.append({
                "day": day + 1,
                "irr": round(irr, 1),
                "swc": round(s[0], 4),
                "dep": round(s[1], 1),
                "gdd": round(s[2], 1),
                "biomass": round(s[4], 1),
                "stress": round(s[5], 4),
            })
    rel = 1.0
    for si in (1, 2, 3, 4):
        d, n = defs[si]
        if n:
            md = d / n
            if md > 1.0:
                md = 1.0
            rel *= max(0.0, 1.0 - KY[si - 1] * md)
    yield_kg = POTENTIAL_YIELD * rel
    mean_stress = stress_sum / max(1, len(weather))
    return {
        "policy": policy,
        "water_mm": round(water, 1),
        "final_biomass": round(s[4], 1),
        "mean_stress": round(mean_stress, 4),
        "yield_kg_ha": round(yield_kg, 1),
        "yield_t_ha": round(yield_kg / 1000.0, 3),
        "wue_kg_per_mm": round(yield_kg / max(1.0, water), 2),
        "trajectory": traj,
    }

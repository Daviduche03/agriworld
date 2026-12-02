import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.models import MAIZE, LOAM, Field, Zone
from sim.simulator import Simulator
from sim.weather import WeatherSeason
from sim.policies import NoIrrigation, FixedSchedule, MoistureThreshold
from world.eval import load_model, RESULTS_DIR
from world.planner import WorldModelPlanner

RESULTS_DIR = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results"

# --- economics ---
MM_TO_M3_PER_HA = 10.0  # 1 mm over 1 ha = 10 m3
CROP_PRICES_USD_PER_KG = [0.10, 0.25, 0.40, 0.60]  # low to high maize price
WATER_PRICES_USD_PER_M3 = [0.0, 0.01, 0.05, 0.10, 0.20]  # free -> expensive pumped water


POLICIES = {
    "rainfed": NoIrrigation(),
    "fixed7_20mm": FixedSchedule(mm=20.0, interval_days=7),
    "threshold": MoistureThreshold(threshold_swc=0.4, depth_mm=25.0),
}


def make_field():
    return Field([Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)],
                 latitude_deg=9.0, planting_doy=90, season_length=180)


def run_policy(field, weather, policy):
    if hasattr(policy, "set_weather"):
        policy.set_weather(weather)
    sim = Simulator(field, weather)
    history = sim.simulate(policy)
    irr = sum(day["z1"].irrigation_used_mm for day in history)
    yield_ = sim.final_yield_kg_ha(history, "z1")
    return yield_ / 1000.0, irr  # t/ha, mm


def profit_per_ha(yield_t_ha, water_mm, crop_price, water_price):
    revenue = yield_t_ha * 1000.0 * crop_price
    water_cost = water_mm * MM_TO_M3_PER_HA * water_price
    return revenue - water_cost


def main():
    climate = sys.argv[1]
    model, ckpt = load_model(os.path.join(RESULTS_DIR, "world_model.pt"))
    model.to("mps")
    field = make_field()

    # run each policy once per seed, average
    seeds = range(3)
    results = {}  # policy -> (mean_yield, mean_water)
    for pname in list(POLICIES) + ["planner"]:
        ys = []
        ws = []
        for seed in seeds:
            weather = WeatherSeason(9.0, 90, 180, seed=seed, climate_profile=climate)
            if pname == "planner":
                pol = WorldModelPlanner(model, ckpt, device="mps", horizon=10,
                                        n_candidates=60, water_cost=1.0)
            else:
                pol = POLICIES[pname]
            y, w = run_policy(field, weather, pol)
            ys.append(y)
            ws.append(w)
            __import__("torch").mps.empty_cache()
        results[pname] = (np.mean(ys), np.mean(ws))

    # report economics
    print(f"### Climate: {climate} ###")
    for cp in CROP_PRICES_USD_PER_KG:
        print(f"\n  crop price ${cp:.2f}/kg:")
        print(f"    {'policy':<14}{'yield t/ha':>10}{'water mm':>9}{'WUE':>7} | " + " ".join(f"${wp:>4}" for wp in WATER_PRICES_USD_PER_M3) + "  profit $/ha @ water price")
        for pname, (y, w) in results.items():
            profits = [profit_per_ha(y, w, cp, wp) for wp in WATER_PRICES_USD_PER_M3]
            wue = y / max(1.0, w) * 1000
            print(f"    {pname:<14}{y:>10.2f}{w:>9.0f}{wue:>7.1f} | " + " ".join(f"{p:>6.0f}" for p in profits))

    # find economic winner at each water price (mid crop price 0.25)
    cp = 0.25
    print(f"\n  Economic winner per water price (crop ${cp:.2f}/kg):")
    for wp in WATER_PRICES_USD_PER_M3:
        best = max(results, key=lambda p: profit_per_ha(results[p][0], results[p][1], cp, wp))
        bestp = profit_per_ha(results[best][0], results[best][1], cp, wp)
        print(f"    water ${wp:>4}/m3 -> {best:<14} ${bestp:8.0f}/ha")


if __name__ == "__main__":
    main()
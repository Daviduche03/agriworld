import json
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

CLIMATES = ["seasonal", "drought", "intermittent", "heavy_rain"]
CLIMATE_LABELS = {"seasonal": "Normal", "drought": "Drought", "intermittent": "Intermittent", "heavy_rain": "Heavy rain"}
POLICIES = ["rainfed", "fixed7", "threshold", "planner"]
MM_TO_M3 = 10.0
WATER_PRICES = [0.0, 0.01, 0.05, 0.10, 0.20]
CROP_PRICE = 0.25


def make_field():
    return Field([Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)],
                 latitude_deg=9.0, planting_doy=90, season_length=180)


def get_policy(name, model, ckpt):
    if name == "rainfed":
        return NoIrrigation()
    if name == "fixed7":
        return FixedSchedule(mm=20.0, interval_days=7)
    if name == "threshold":
        return MoistureThreshold(threshold_swc=0.4, depth_mm=25.0)
    if name == "planner":
        return WorldModelPlanner(model, ckpt, device="mps", horizon=10, n_candidates=60, water_cost=1.0)
    raise ValueError(name)


def main():
    model, ckpt = load_model(os.path.join(RESULTS_DIR, "world_model.pt"))
    model.to("mps")
    field = make_field()
    seeds = range(3)

    all_data = {}
    for climate in CLIMATES:
        climate_data = {}
        for pname in POLICIES:
            ys, ws = [], []
            for seed in seeds:
                weather = WeatherSeason(9.0, 90, 180, seed=seed, climate_profile=climate)
                pol = get_policy(pname, model, ckpt)
                if hasattr(pol, "set_weather"):
                    pol.set_weather(weather)
                sim = Simulator(field, weather)
                history = sim.simulate(pol)
                w = sum(day["z1"].irrigation_used_mm for day in history)
                y = sim.final_yield_kg_ha(history, "z1") / 1000.0
                ys.append(y)
                ws.append(w)
                __import__("torch").mps.empty_cache()
            climate_data[pname] = {"yield": float(np.mean(ys)), "water": float(np.mean(ws))}
        all_data[climate] = climate_data
        print(f"done {climate}", flush=True)

    with open(os.path.join(RESULTS_DIR, "econ_profit_data.json"), "w") as f:
        json.dump(all_data, f)
    print("saved econ_profit_data.json")


if __name__ == "__main__":
    main()
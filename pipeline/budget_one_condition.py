import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.models import MAIZE, LOAM, SANDY_LOAM, CLAY_LOAM, Field, Zone
from sim.simulator import Simulator
from sim.weather import WeatherSeason
from world.eval import load_model, RESULTS_DIR
from world.planner import WorldModelPlanner

RESULTS_DIR = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results"

CONDITIONS = [
    ("normal_rain", LOAM, "seasonal"),
    ("drought", LOAM, "drought"),
    ("sandy_soil", SANDY_LOAM, "seasonal"),
    ("clay_soil", CLAY_LOAM, "seasonal"),
    ("heavy_rain", LOAM, "heavy_rain"),
]
BUDGETS = [0, 100, 200, 300, 500, 700]
SEEDS = range(1)


def make_field(soil=LOAM):
    return Field([Zone(name="z1", crop=MAIZE, soil=soil, area_ha=2.0)],
                 latitude_deg=9.0, planting_doy=90, season_length=180)


def run_budget(field, weather, planner):
    planner.reset()
    planner.set_weather(weather)
    sim = Simulator(field, weather)
    history = sim.simulate(planner)
    irr = sum(day["z1"].irrigation_used_mm for day in history)
    yield_ = sim.final_yield_kg_ha(history, "z1")
    return yield_, irr


def main():
    ci = int(sys.argv[1])
    cname, soil, climate = CONDITIONS[ci]

    model, ckpt = load_model(os.path.join(RESULTS_DIR, "world_model.pt"))
    model.to("mps")

    field = make_field(soil=soil)
    ys = []
    ws = []
    for budget in BUDGETS:
        yl = []
        wl = []
        for seed in SEEDS:
            weather = WeatherSeason(field.latitude_deg, field.planting_doy, field.season_length,
                                    seed=seed, climate_profile=climate)
            planner = WorldModelPlanner(model, ckpt, device="mps", horizon=10,
                                        n_candidates=40, budget_mm=budget, water_cost=1.0)
            y, w = run_budget(field, weather, planner)
            yl.append(y)
            wl.append(w)
            import torch
            torch.mps.empty_cache()
        ys.append(np.mean(yl) / 1000)
        ws.append(np.mean(wl))

    total_rain = sum(WeatherSeason(9.0, 90, 180, seed=0, climate_profile=climate).days[i]["rain_mm"]
                     for i in range(180))
    maxy = max(ys)
    opt = None
    for b, y in zip(BUDGETS, ys):
        if y >= 0.98 * maxy:
            opt = b
            break

    out = {"name": cname, "budgets": BUDGETS, "yield": ys, "water": ws,
           "total_rain": total_rain, "optimal": opt}
    with open(os.path.join(RESULTS_DIR, f"curve_{cname}.json"), "w") as f:
        json.dump(out, f)

    print(f"=== {cname} (rainfall ~{total_rain:.0f} mm) ===", flush=True)
    print(f"  {'budget':>8}{'yield':>9}{'water':>8}{'WUE':>8}", flush=True)
    for b, yi, wi in zip(BUDGETS, ys, ws):
        print(f"  {b:>8}{yi:>8.2f}{wi:>8.0f}{yi/max(1,wi)*1000:>8.1f}", flush=True)
    print(f"  --> OPTIMAL budget = {opt} mm (max yield ~{maxy:.2f} t/ha)", flush=True)


if __name__ == "__main__":
    main()
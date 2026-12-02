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


def curve_for_condition(model, ckpt, field, climate, budgets, seeds):
    """Return (budgets, yields_t_ha, waters_used) averaged over seeds."""
    ys = {b: [] for b in budgets}
    ws = {b: [] for b in budgets}
    for seed in seeds:
        weather = WeatherSeason(field.latitude_deg, field.planting_doy, field.season_length,
                                seed=seed, climate_profile=climate)
        for budget in budgets:
            planner = WorldModelPlanner(model, ckpt, device="mps", horizon=10,
                                        n_candidates=40, budget_mm=budget)
            y, w = run_budget(field, weather, planner)
            ys[budget].append(y)
            ws[budget].append(w)
            import torch
            torch.mps.empty_cache()
    return ([b if b is not None else 99999 for b in budgets],
            [np.mean(ys[b]) / 1000 for b in budgets],
            [np.mean(ws[b]) for b in budgets])


def find_optimal(budgets, yields, waters):
    """Optimal = budget beyond which yield no longer meaningfully improves.
    Defined as the smallest budget where yield is within 2% of the max yield."""
    maxy = max(yields)
    opt = None
    for b, y in zip(budgets, yields):
        if y >= 0.98 * maxy:
            opt = b
            break
    return opt, maxy


def main():
    model, ckpt = load_model(os.path.join(RESULTS_DIR, "world_model.pt"))
    model.to("mps")

    budgets = [0, 100, 200, 300, 500, 700, 1000, None]
    seeds = range(3)

    conditions = [
        ("normal_rain", LOAM, "seasonal"),
        ("drought", LOAM, "drought"),
        ("sandy_soil", SANDY_LOAM, "seasonal"),
        ("clay_soil", CLAY_LOAM, "seasonal"),
        ("heavy_rain", LOAM, "heavy_rain"),
    ]

    all_out = {}
    for cname, soil, climate in conditions:
        field = make_field(soil=soil)
        b, y, w = curve_for_condition(model, ckpt, field, climate, budgets, seeds)
        opt, maxy = find_optimal(b, y, w)
        total_rain = np.mean([sum(WeatherSeason(9.0, 90, 180, seed=s, climate_profile=climate).days[i]["rain_mm"]
                                  for i in range(180)) for s in seeds])
        print(f"\n=== {cname} (total rainfall ~{total_rain:.0f} mm) ===")
        print(f"  {'budget':>8}{'yield t/ha':>12}{'water used':>12}{'WUE':>8}")
        for bi, yi, wi in zip(b, y, w):
            print(f"  {bi:>8}{yi:>12.2f}{wi:>12.0f}{yi/max(1,wi)*1000:>8.1f}")
        print(f"  --> OPTIMAL (max yield ~{maxy:.2f} t/ha reached at) budget = {opt} mm")
        all_out[cname] = {"budgets": b, "yield": y, "water": w, "optimal": opt}

    with open(os.path.join(RESULTS_DIR, "budget_curve_all.json"), "w") as f:
        json.dump(all_out, f)
    print("\nSaved budget_curve_all.json")


if __name__ == "__main__":
    main()
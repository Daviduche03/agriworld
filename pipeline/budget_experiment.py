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


def make_field():
    return Field([Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)],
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
    model, ckpt = load_model(os.path.join(RESULTS_DIR, "world_model.pt"))
    model.to("mps")

    budgets = [0, 100, 200, 300, 500, 700, 1000, None]
    seeds = range(5)
    field = make_field()

    print("Budget (mm) |  yield t/ha  |  water used  |  WUE")
    print("-" * 50)
    results = []
    for budget in budgets:
        yields = []
        waters = []
        for seed in seeds:
            weather = WeatherSeason(field.latitude_deg, field.planting_doy, field.season_length, seed=seed)
            planner = WorldModelPlanner(model, ckpt, device="mps", horizon=10,
                                        n_candidates=40, budget_mm=budget)
            y, w = run_budget(field, weather, planner)
            yields.append(y)
            waters.append(w)
            if hasattr(__import__("torch").backends, "mps"):
                __import__("torch").mps.empty_cache()
        cy = np.mean(yields) / 1000
        cw = np.mean(waters)
        label = "unlimited" if budget is None else f"{budget}"
        wue = cy / max(1.0, cw) * 1000
        print(f"{label:>12} |   {cy:8.2f}   |  {cw:8.0f}    | {wue:6.1f}")
        results.append((budget, cy, cw))

    # Also compare unlimited fixed/threshold for reference
    print("\nReference (unlimited water):")
    for name, pol in [("rainfed", NoIrrigation()), ("fixed7_20mm", FixedSchedule(mm=20, interval_days=7)),
                      ("threshold", MoistureThreshold(0.4, 25))]:
        ys = [];
        ws = []
        for seed in seeds:
            weather = WeatherSeason(field.latitude_deg, field.planting_doy, field.season_length, seed=seed)
            sim = Simulator(field, weather)
            history = sim.simulate(pol)
            ys.append(sim.final_yield_kg_ha(history, "z1"))
            ws.append(sum(d["z1"].irrigation_used_mm for d in history))
        print(f"  {name:<12} yield {np.mean(ys)/1000:.2f} t/ha, water {np.mean(ws):.0f} mm")

    # Save the response curve for plotting
    import json
    with open(os.path.join(RESULTS_DIR, "budget_curve.json"), "w") as f:
        json.dump({"budgets": [b if b is not None else 99999 for b in budgets],
                   "yield": [r[1] for r in results], "water": [r[2] for r in results]}, f)
    print("\nSaved budget_curve.json")


if __name__ == "__main__":
    main()
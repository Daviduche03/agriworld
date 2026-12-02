import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.models import MAIZE, LOAM, SANDY_LOAM, CLAY_LOAM, Field, Zone
from sim.simulator import Simulator
from sim.weather import WeatherSeason
from sim.policies import NoIrrigation, FixedSchedule, MoistureThreshold, StageAwareThreshold
from world.eval import load_model, RESULTS_DIR
from world.planner import WorldModelPlanner

RESULTS_DIR = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results"


def run_season(field, weather, policy):
    if hasattr(policy, "set_weather"):
        policy.set_weather(weather)
    sim = Simulator(field, weather)
    history = sim.simulate(policy)
    irr = sum(day["z1"].irrigation_used_mm for day in history)
    stress = sum(day["z1"].stress_factor for day in history) / max(1, len(history))
    yield_ = sim.final_yield_kg_ha(history, "z1")
    return yield_, irr, stress


def make_field(soil=LOAM, initial_swc=0.7, planting_doy=90, latitude=9.0):
    zone = Zone(name="z1", crop=MAIZE, soil=soil, area_ha=2.0, initial_swc_frac=initial_swc)
    return Field([zone], latitude_deg=latitude, planting_doy=planting_doy, season_length=180)


def load_planner():
    model, ckpt = load_model(os.path.join(RESULTS_DIR, "world_model.pt"))
    model.to("mps")
    planner = WorldModelPlanner(model, ckpt, device="mps", horizon=10, n_candidates=40)
    return planner


def compare(field, climate, seed, planner, label):
    weather = WeatherSeason(field.latitude_deg, field.planting_doy, field.season_length,
                            seed=seed, climate_profile=climate)
    rains = sum(d["rain_mm"] for d in weather.days)
    rows = []
    for name, pol in [
        ("rainfed", NoIrrigation()),
        ("fixed7", FixedSchedule(mm=20.0, interval_days=7)),
        ("threshold", MoistureThreshold(threshold_swc=0.4, depth_mm=25.0)),
        ("planner", planner),
    ]:
        y, irr, stress = run_season(field, weather, pol)
        rows.append((name, y, irr, stress))
    print(f"\n--- {label} (total rainfall {rains:.0f} mm) ---")
    print(f"{'policy':<10}{'yield t/ha':>12}{'water mm':>10}{'stress':>8}{'WUE kg/mm':>12}")
    for name, y, irr, stress in rows:
        wue = y / max(1.0, irr)
        print(f"{name:<10}{y/1000:>12.2f}{irr:>10.0f}{1-stress:>8.3f}{wue:>12.1f}")
    return rows


def main():
    planner = load_planner()
    seed = 0

    print("#" * 70)
    print("# STRESS TEST 1: WEATHER / CLIMATE SCENARIOS (LOAM, maize)")
    print("#" * 70)
    for climate in ["seasonal", "drought", "intermittent", "heavy_rain"]:
        field = make_field()
        compare(field, climate, seed, planner, f"climate={climate}")

    print("\n" + "#" * 70)
    print("# STRESS TEST 2: SOIL TYPES (seasonal weather)")
    print("#" * 70)
    for soil, name in [(LOAM, "loam"), (SANDY_LOAM, "sandy_loam"), (CLAY_LOAM, "clay_loam")]:
        field = make_field(soil=soil)
        compare(field, "seasonal", seed, planner, f"soil={name}")

    print("\n" + "#" * 70)
    print("# STRESS TEST 3: INITIAL SOIL WATER CONTENT (loam, seasonal)")
    print("#" * 70)
    for swc in [0.3, 0.5, 0.7, 0.9]:
        field = make_field(initial_swc=swc)
        compare(field, "seasonal", seed, planner, f"initial_swc={swc}")

    print("\n" + "#" * 70)
    print("# STRESS TEST 4: PLANTING DATES (loam, seasonal)")
    print("#" * 70)
    for doy in [60, 90, 120, 150]:
        field = make_field(planting_doy=doy)
        compare(field, "seasonal", seed, planner, f"planting_doy={doy}")

    print("\n" + "#" * 70)
    print("# STRESS TEST 5: WEATHER TRAJECTORIES (different seeds = different years)")
    print("#" * 70)
    field = make_field()
    for s in [0, 5, 10, 20]:
        compare(field, "seasonal", s, planner, f"weather_seed={s}")

    print("\n" + "#" * 70)
    print("# STRESS TEST 6: DROUGHT ACROSS SOILS (does the planner survive drought everywhere?)")
    print("#" * 70)
    for soil, name in [(LOAM, "loam"), (SANDY_LOAM, "sandy_loam"), (CLAY_LOAM, "clay_loam")]:
        field = make_field(soil=soil)
        compare(field, "drought", seed, planner, f"drought + {name}")


if __name__ == "__main__":
    main()
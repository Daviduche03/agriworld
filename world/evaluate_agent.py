import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.models import MAIZE, LOAM, Field, Zone
from sim.policies import NoIrrigation, FixedSchedule, MoistureThreshold, StageAwareThreshold
from sim.simulator import Simulator
from sim.weather import WeatherSeason
from world.eval import load_model, RESULTS_DIR
from world.planner import WorldModelPlanner


def build_field():
    zones = [Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)]
    return Field(zones, latitude_deg=9.0, planting_doy=90, season_length=180)


def run_with_weather(field, weather_seed, policy, latitude_deg=None):
    """Run one episode, giving the policy access to the weather (for lookahead)."""
    lat = latitude_deg if latitude_deg is not None else field.latitude_deg
    weather = WeatherSeason(lat, field.planting_doy, field.season_length, seed=weather_seed)
    if hasattr(policy, "set_weather"):
        policy.set_weather(weather)
    sim = Simulator(field, weather)
    history = sim.simulate(policy)
    results = {}
    for zone in field.zones:
        yield_ = sim.final_yield_kg_ha(history, zone.name)
        irr = sum(day[zone.name].irrigation_used_mm for day in history)
        stress = sum(day[zone.name].stress_factor for day in history) / max(1, len(history))
        results[zone.name] = {
            "yield_kg_ha": yield_,
            "irrigation_mm": irr,
            "mean_stress": stress,
            "biomass_kg_ha": history[-1][zone.name].biomass_kg_ha,
            "wue_kg_ha_mm": yield_ / max(1.0, irr),
        }
    return results


BASELINES = {
    "rainfed": NoIrrigation(),
    "fixed7_20mm": FixedSchedule(mm=20.0, interval_days=7),
    "fixed14_15mm": FixedSchedule(mm=15.0, interval_days=14),
    "threshold0.4": MoistureThreshold(threshold_swc=0.4, depth_mm=25.0),
    "stageaware": StageAwareThreshold(),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="world_model.pt", help="world model checkpoint")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--candidates", type=int, default=40)
    ap.add_argument("--water-cost", type=float, default=0.0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--model-seed", type=int, default=0)
    args = ap.parse_args()

    device = args.device or ("mps" if __import__("torch").backends.mps.is_available() else "cpu")
    model, ckpt = load_model(os.path.join(RESULTS_DIR, args.ckpt))
    model.to(device)

    field = build_field()
    agents = {
        "world_model_agent": WorldModelPlanner(
            model, ckpt, device=device,
            horizon=args.horizon, n_candidates=args.candidates,
            water_cost=args.water_cost, seed=args.model_seed,
        ),
    }
    all_policies = {**BASELINES, **agents}

    print(f"=== Decision agent vs baselines ({args.seeds} seasons) ===")
    header = f"{'policy':<18}{'yield t/ha':>12}{'water mm':>10}{'stress':>8}{'WUE kg/mm':>12}"
    print(header)
    print("-" * len(header))
    agg = {name: {k: [] for k in ["yield_kg_ha", "irrigation_mm", "mean_stress", "wue_kg_ha_mm"]} for name in all_policies}
    for seed in range(args.seeds):
        for name, policy in all_policies.items():
            res = run_with_weather(field, seed, policy)
            for k in agg[name]:
                agg[name][k].append(res["z1"][k])
    for name, d in agg.items():
        y = np.mean(d["yield_kg_ha"]) / 1000
        w = np.mean(d["irrigation_mm"])
        s = np.mean(d["mean_stress"])
        wue = np.mean(d["wue_kg_ha_mm"])
        print(f"{name:<18}{y:>12.2f}{w:>10.1f}{1.0-s:>8.3f}{wue:>12.1f}")


if __name__ == "__main__":
    main()
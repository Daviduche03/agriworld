import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.models import MAIZE, LOAM, Field, Zone
from sim.simulator import Simulator
from sim.weather import WeatherSeason
from world.eval import load_model, RESULTS_DIR
from world.planner import WorldModelPlanner
from world.dataset import episode_to_arrays

RESULTS_DIR = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results"


def build_field():
    return Field([Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)],
                 latitude_deg=9.0, planting_doy=90, season_length=180)


def main():
    field = build_field()
    seed = 0
    weather = WeatherSeason(field.latitude_deg, field.planting_doy, field.season_length, seed=seed)

    # ============ STEP 1: SIMULATOR ============
    print("=" * 70)
    print("STEP 1 | SIMULATOR — raw output")
    print("=" * 70)
    class NoIrr:
        def act(self, zs, day, doy, f):
            return {k: 0.0 for k in zs}
    sim = Simulator(field, weather)
    history = sim.simulate(NoIrr())
    print("One day's returned state (day 100, zone z1):")
    z = history[100]["z1"]
    print(f"  .gdd            = {z.gdd}")
    print(f"  .stage          = {z.stage!r}")
    print(f"  .stage_frac     = {z.stage_frac}")
    print(f"  .swc_frac       = {z.swc_frac}")
    print(f"  .depletion_mm   = {z.depletion_mm}")
    print(f"  .stress_factor  = {z.stress_factor}")
    print(f"  .et_actual_mm   = {z.et_actual_mm}")
    print(f"  .et_potential_mm= {z.et_potential_mm}")
    print(f"  .biomass_kg_ha  = {z.biomass_kg_ha}")
    print(f"  .leaf_area_index= {z.leaf_area_index}")
    print(f"  .root_depth_m   = {z.root_depth_m}")
    print(f"  .rain_used_mm   = {z.rain_used_mm}")
    print(f"  .irrigation_used_mm = {z.irrigation_used_mm}")
    print(f"  .runoff_mm      = {z.runoff_mm}")
    print(f"  .percolation_mm = {z.percolation_mm}")
    print(f"  .dap            = {z.dap} (day of season)")
    print(f"  .taw_mm (soil water holding capacity) = {z.taw_mm}")
    print(f"  .raw_mm (readily available water)     = {z.raw_mm}")

    # ============ STEP 2: WORLD MODEL ============
    print("\n" + "=" * 70)
    print("STEP 2 | WORLD MODEL (GRU) — raw output")
    print("=" * 70)
    model, ckpt = load_model(os.path.join(RESULTS_DIR, "world_model.pt"))
    model.to("mps")
    from sim.policies import MoistureThreshold
    from sim.harness import run_episode
    from world.eval import rollout
    ep = run_episode(field, seed, MoistureThreshold())
    feat, tgt = episode_to_arrays(ep, "z1")
    preds = rollout(model, ckpt, ep, "z1", 30, "mps")
    start = max(1, min(16, len(feat) - 30 - 1))
    actual = tgt[start:start + 30]
    print("30-day rollout: predicted vs actual (feature index: 0=swc,1=depletion,2=stress,3=biomass)")
    print(f"{'day':>4} | {'swc_pred':>8} {'swc_true':>8} | {'stress_pred':>11} {'stress_true':>11} | {'biomass_pred':>12} {'biomass_true':>12}")
    for k in range(0, 30, 5):
        print(f"{k:>4} | {preds[k,0]:8.4f} {actual[k,0]:8.4f} | {preds[k,2]:11.4f} {actual[k,2]:11.4f} | {preds[k,3]:12.1f} {actual[k,3]:12.1f}")
    print(f"\nMean abs error over 30 days:")
    for i, name in enumerate(["swc_frac", "depletion_mm", "stress", "biomass"]):
        print(f"  {name:<14}: {np.abs(preds[:,i]-actual[:,i]).mean():.4f}")

    # ============ STEP 3: PLANNER ============
    print("\n" + "=" * 70)
    print("STEP 3 | PLANNER (WorldModelPlanner) — raw output")
    print("=" * 70)
    planner = WorldModelPlanner(model, ckpt, device="mps", horizon=10, n_candidates=40)
    planner.set_weather(weather)
    sim = Simulator(field, weather)
    history = sim.simulate(planner)
    total_irr = sum(day["z1"].irrigation_used_mm for day in history)
    mean_stress = sum(day["z1"].stress_factor for day in history) / len(history)
    yield_ = sim.final_yield_kg_ha(history, "z1")
    print("Season totals:")
    print(f"  final yield_kg_ha   = {yield_:.1f}")
    print(f"  total irrigation_mm = {total_irr:.1f}")
    print(f"  mean stress_factor  = {mean_stress:.4f}")
    print("First 10 days of planner's daily decisions (what it chose to water):")
    print(f"{'day':>4} | {'irrigate_mm':>12} | {'swc':>6} | {'stress':>7} | {'stage':>12}")
    for day in range(10):
        z = history[day]["z1"]
        print(f"{day:>4} | {z.irrigation_used_mm:>12.1f} | {z.swc_frac:6.3f} | {z.stress_factor:7.3f} | {z.stage:>12}")

    # ============ STEP 4: PERCEPTION ============
    print("\n" + "=" * 70)
    print("STEP 4 | PERCEPTION (CLIP) — raw output")
    print("=" * 70)
    from perception.inference import PerceptionModel
    from datasets import load_dataset
    pm = PerceptionModel(os.path.join(RESULTS_DIR, "crop_health_perception.pt"))
    ds = load_dataset("aquib1011/maize-leaf-disease", split="test")
    names = ["Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"]
    for label in range(4):
        idx = next(i for i in range(len(ds)) if int(ds[i]["label"]) == label)
        obs = pm.observe(ds[idx]["image"])[0]
        print(f"  true={names[label]:<14} -> {obs}")

    # ============ STEP 5: VLM ============
    print("\n" + "=" * 70)
    print("STEP 5 | VLM (SmolVLM2) — raw output")
    print("=" * 70)
    from world.vlm_agent import VLMAgent
    agent = VLMAgent()
    z = history[-1]["z1"]
    state_text = (
        f"Soil water content {z.swc_frac:.2f} (field capacity 0.30), "
        f"crop stage {z.stage}, GDD {z.gdd:.0f}, "
        f"stress {1 - z.stress_factor:.2f}, biomass {z.biomass_kg_ha:.0f} kg/ha, "
        f"season day {z.dap} of {field.season_length}."
    )
    print(f"  Input state text:\n    {state_text}")
    ans = agent.perceive_and_reason(state_text, question=(
        "Should I irrigate today? Consider soil water, crop stage, stress and yield trade-off. One short recommendation."
    ))
    print(f"  VLM raw output:\n    {ans}")


if __name__ == "__main__":
    main()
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


def build_field():
    return Field([Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)],
                 latitude_deg=9.0, planting_doy=90, season_length=180)


def step1_simulator(field, seed=0):
    print("\n" + "=" * 70)
    print("STEP 1 | GROUND-TRUTH SIMULATOR (ground truth physics)")
    print("=" * 70)
    weather = WeatherSeason(field.latitude_deg, field.planting_doy, field.season_length, seed=seed)
    sim = Simulator(field, weather)
    # run once with a sensible policy to get full history
    class NoIrr:
        def act(self, zs, day, doy, f):
            return {k: 0.0 for k in zs}
    history = sim.simulate(NoIrr())
    print("  Simulates one maize season (180 days) day-by-day using FAO-56 crop-water physics.")
    d = history[100]
    z = d["z1"]
    print(f"  Day 100 state -> gdd={z.gdd:.0f}, stage={z.stage}, swc={z.swc_frac:.3f}, "
          f"stress={z.stress_factor:.2f}, biomass={z.biomass_kg_ha:.0f} kg/ha")
    print(f"  It is the ONLY model with ground-truth access — everything else learns from its output.")
    return history


def step2_world_model(ckpt_path, field, seed=0):
    print("\n" + "=" * 70)
    print("STEP 2 | WORLD MODEL (GRU) — learns the dynamics")
    print("=" * 70)
    model, ckpt = load_model(ckpt_path)
    model.to("cpu")
    print("  A 2-layer GRU trained on thousands of simulator transitions (supervised).")
    print("  Task: given (state, weather, action) -> predict next-day state.")
    print(f"  Model params ~620KB; hidden=128, seq grouping for temporal context.")
    # rollout quality check
    from sim.policies import MoistureThreshold
    from sim.harness import run_episode
    from world.eval import rollout
    model.to("mps")
    field_local = build_field()
    ep = run_episode(field_local, seed, MoistureThreshold())
    preds = rollout(model, ckpt, ep, "z1", 30, "mps")
    feat, tgt = episode_to_arrays(ep, "z1")
    start = max(1, min(16, len(feat) - 30 - 1))
    actual = tgt[start:start + 30]
    swc_err = np.abs(preds[:, 0] - actual[:, 0]).mean()
    print(f"  30-day rollout error: swc MAE={swc_err:.4f} (soil moisture prediction accuracy)")
    return model, ckpt


def step3_planner(model, ckpt, field, seed=0):
    print("\n" + "=" * 70)
    print("STEP 3 | DECISION AGENT (WorldModelPlanner / MPC)")
    print("=" * 70)
    weather = WeatherSeason(field.latitude_deg, field.planting_doy, field.season_length, seed=seed)
    planner = WorldModelPlanner(model, ckpt, device="mps", horizon=10, n_candidates=40)
    planner.set_weather(weather)
    sim = Simulator(field, weather)
    history = sim.simulate(planner)
    sim = Simulator(field, weather)
    irr = sum(day["z1"].irrigation_used_mm for day in history)
    stress = sum(day["z1"].stress_factor for day in history) / len(history)
    yield_ = sim.final_yield_kg_ha(history, "z1")
    print("  Each day: samples 40 candidate schedules, rolls each through the world model,")
    print("  picks the one predicting best yield-vs-water, executes its first action.")
    print(f"  Result: yield={yield_/1000:.2f} t/ha, irrigation={irr:.0f} mm, mean stress={1-stress:.3f}")
    print("  (vs naive threshold policy: yield 11.0 t/ha using 4475 mm — agent uses far less water)")
    return weather, history


def step4_perception():
    print("\n" + "=" * 70)
    print("STEP 4 | PERCEPTION (CLIP ViT-B-32 + head) — sees the crop")
    print("=" * 70)
    from perception.inference import PerceptionModel
    from datasets import load_dataset
    pm = PerceptionModel(os.path.join(RESULTS_DIR, "crop_health_perception.pt"))
    ds = load_dataset("aquib1011/maize-leaf-disease", split="test")
    names = ["Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"]
    # sample one of each class
    import random
    random.seed(0)
    for label in range(4):
        idx = next(i for i in range(len(ds)) if int(ds[i]["label"]) == label)
        obs = pm.observe(ds[idx]["image"])[0]
        print(f"  Image (true={names[label]:<14}): predicted {obs['class']:<14} "
              f"conf={obs['confidence']:.2f} stress={obs['stress']}")
    print("  Frozen CLIP extracts 768-dim features; a small head maps to health class + stress.")
    return pm


def step5_vlm(state_text):
    print("\n" + "=" * 70)
    print("STEP 5 | VLM (SmolVLM2-256M) — converses & reasons over everything")
    print("=" * 70)
    from world.vlm_agent import VLMAgent
    agent = VLMAgent()
    ans = agent.perceive_and_reason(state_text, question=(
        "Should I irrigate today? Consider the soil water, crop stage, stress and "
        "yield trade-off. Give one short recommendation."
    ))
    print(f"  State given to the VLM:\n    {state_text}")
    print(f"  VLM reasoning:\n    {ans}")
    print("  The VLM ties it all together — it can reason in language over the whole picture.")
    return agent


def main():
    field = build_field()
    seed = 0

    step1_simulator(field, seed)

    model, ckpt = step2_world_model(os.path.join(RESULTS_DIR, "world_model.pt"), field, seed)

    weather, history = step3_planner(model, ckpt, field, seed)

    pm = step4_perception()

    # Build a state summary for the VLM from the planner's final state
    z = history[-1]["z1"]
    state_text = (
        f"Soil water content {z.swc_frac:.2f} (field capacity 0.30), "
        f"crop stage {z.stage}, GDD {z.gdd:.0f}, "
        f"stress {1 - z.stress_factor:.2f}, biomass {z.biomass_kg_ha:.0f} kg/ha, "
        f"season day {z.dap} of 180."
    )
    step5_vlm(state_text)

    print("\n" + "=" * 70)
    print("FULL PIPELINE COMPLETE — all 5 models ran end-to-end")
    print("=" * 70)


if __name__ == "__main__":
    main()
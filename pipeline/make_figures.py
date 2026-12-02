import json
import os
import sys

sys.path.insert(0, "/var/folders/38/pdgh04b14338wjbvmspdhzp00000gn/T/opencode/pydeps")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results"

CLIMATES = ["seasonal", "drought", "intermittent", "heavy_rain"]
CLIMATE_LABELS = {"seasonal": "Normal", "drought": "Drought", "intermittent": "Intermittent", "heavy_rain": "Heavy rain"}
POLICIES = ["rainfed", "fixed7", "threshold", "planner"]
POLICY_LABELS = {"rainfed": "Rainfed", "fixed7": "Fixed 20mm/7d", "threshold": "Threshold (flood)", "planner": "World-model planner"}
POLICY_COLORS = {"rainfed": "#999999", "fixed7": "#1f77b4", "threshold": "#d62728", "planner": "#2ca02c"}
MM_TO_M3 = 10.0
WATER_PRICES = [0.0, 0.01, 0.05, 0.10, 0.20]
CROP_PRICE = 0.25


def profit(yield_t, water_mm, wp):
    return yield_t * 1000 * CROP_PRICE - water_mm * MM_TO_M3 * wp


def fig1_budget_curve():
    """Figure 1: yield vs actual water used per policy across climates (Pareto-style).

    Uses unlimited-run data (planner + baselines) to show the real water-yield
    tradeoff without budget-allocation artifacts.
    """
    with open(os.path.join(RESULTS_DIR, "econ_profit_data.json")) as f:
        data = json.load(f)
    markers = {"rainfed": "o", "fixed7": "s", "threshold": "^", "planner": "D"}
    fig, ax = plt.subplots(figsize=(8, 5.5))
    # plot each climate as a faint group, but overlay all policies
    for p in POLICIES:
        xs, ys = [], []
        for climate in CLIMATES:
            xs.append(data[climate][p]["water"])
            ys.append(data[climate][p]["yield"])
        ax.scatter(xs, ys, marker=markers[p], s=90, color=POLICY_COLORS[p],
                   label=POLICY_LABELS[p], alpha=0.75)
    # annotate the planner's normal-climate point
    pn = data["seasonal"]["planner"]
    ax.annotate("planner (normal)", (pn["water"], pn["yield"]),
                textcoords="offset points", xytext=(8, -12), fontsize=9, color=POLICY_COLORS["planner"])
    tn = data["seasonal"]["threshold"]
    ax.annotate("threshold flood (normal)", (tn["water"], tn["yield"]),
                textcoords="offset points", xytext=(-10, 8), fontsize=9, color=POLICY_COLORS["threshold"])
    ax.set_xlabel("Actual water used (mm)")
    ax.set_ylabel("Yield (t/ha)")
    ax.set_title("Yield vs water used per policy (all climates)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "fig1_budget_curves.png"), dpi=150)
    plt.close(fig)


def fig2_policy_compare():
    """Figure 2: grouped bars - yield and water per policy per climate."""
    with open(os.path.join(RESULTS_DIR, "econ_profit_data.json")) as f:
        data = json.load(f)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), sharey=False)
    for ax, climate in enumerate(CLIMATES):
        d = data[climate]
        x = np.arange(len(POLICIES))
        yields_ = [d[p]["yield"] for p in POLICIES]
        waters = [d[p]["water"] for p in POLICIES]
        bars = axes[ax].bar(x, yields_, color=[POLICY_COLORS[p] for p in POLICIES], width=0.6)
        for xi, (yi, wi) in enumerate(zip(yields_, waters)):
            axes[ax].text(xi, yi + 0.2, f"{yi:.1f}\n({wi:.0f}mm)", ha="center", fontsize=7)
        axes[ax].set_title(CLIMATE_LABELS[climate])
        axes[ax].set_xticks(x)
        axes[ax].set_xticklabels([POLICY_LABELS[p] for p in POLICIES], rotation=30, ha="right", fontsize=8)
        axes[ax].set_ylabel("Yield (t/ha)")
        axes[ax].set_ylim(0, 12)
        axes[ax].grid(True, axis="y", alpha=0.3)
    fig.suptitle("Yield per policy by climate (water use in mm below each bar)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(RESULTS_DIR, "fig2_policy_yield.png"), dpi=150)
    plt.close(fig)


def fig3_economics():
    """Figure 3: profit vs water price, one panel per climate."""
    with open(os.path.join(RESULTS_DIR, "econ_profit_data.json")) as f:
        data = json.load(f)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), sharey=False)
    for ax, climate in enumerate(CLIMATES):
        d = data[climate]
        for p in POLICIES:
            profits = [profit(d[p]["yield"], d[p]["water"], wp) for wp in WATER_PRICES]
            axes[ax].plot(WATER_PRICES, profits, "o-", lw=2, color=POLICY_COLORS[p], label=POLICY_LABELS[p])
        axes[ax].axhline(0, color="black", lw=0.8, ls="--")
        axes[ax].set_title(CLIMATE_LABELS[climate])
        axes[ax].set_xlabel("Water price ($/m³)")
        axes[ax].set_ylabel("Profit ($/ha)")
        axes[ax].grid(True, alpha=0.3)
        axes[ax].legend(fontsize=7, loc="best")
    fig.suptitle(f"Profit vs water price per policy (maize @ ${CROP_PRICE}/kg)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(RESULTS_DIR, "fig3_economics.png"), dpi=150)
    plt.close(fig)


def fig4_rollout():
    """Figure 4: world model rollout - predicted vs actual state trajectory."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from sim.models import MAIZE, LOAM, Field, Zone
    from sim.policies import FixedSchedule
    from sim.harness import run_episode
    from world.dataset import episode_to_arrays
    from world.eval import load_model, rollout
    model, ckpt = load_model(os.path.join(RESULTS_DIR, "world_model.pt"))
    model.to("mps")
    field = Field([Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)], latitude_deg=9.0, planting_doy=90, season_length=180)
    ep = run_episode(field, 0, FixedSchedule(mm=20, interval_days=7))
    feat, tgt = episode_to_arrays(ep, "z1")
    preds = rollout(model, ckpt, ep, "z1", 30, "mps")
    start = max(1, min(16, len(feat) - 30 - 1))
    actual = tgt[start:start + 30]
    days = np.arange(30)
    names = ["Soil water content", "Depletion (mm)", "Stress (0-1)", "Biomass (kg/ha)"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for i, ax in enumerate(axes):
        ax.plot(days, actual[:, i], "o-", color="#1f77b4", lw=2, label="Ground truth")
        ax.plot(days, preds[:, i], "s--", color="#d62728", lw=2, label="World model")
        ax.set_title(names[i])
        ax.set_xlabel("Day of rollout")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("World model 30-day rollout: predicted vs ground truth")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "fig4_rollout.png"), dpi=150)
    plt.close(fig)


def fig_summary():
    """Combined 2x2 publication panel with captions."""
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (a) yield vs water used
    with open(os.path.join(RESULTS_DIR, "econ_profit_data.json")) as f:
        data = json.load(f)
    ax = axes[0, 0]
    markers = {"rainfed": "o", "fixed7": "s", "threshold": "^", "planner": "D"}
    for p in POLICIES:
        xs = [data[c][p]["water"] for c in CLIMATES]
        ys = [data[c][p]["yield"] for c in CLIMATES]
        ax.scatter(xs, ys, marker=markers[p], s=80, color=POLICY_COLORS[p], label=POLICY_LABELS[p], alpha=0.75)
    ax.set_xlabel("Actual water used (mm)")
    ax.set_ylabel("Yield (t/ha)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("(a) Yield vs water used by policy")

    # (b) yield per policy per climate
    ax = axes[0, 1]
    x = np.arange(len(POLICIES))
    for climate in CLIMATES:
        d = data[climate]
        ys = [d[p]["yield"] for p in POLICIES]
        ax.plot(x, ys, "o-", lw=1.8, label=CLIMATE_LABELS[climate])
    ax.set_xticks(x)
    ax.set_xticklabels([POLICY_LABELS[p] for p in POLICIES], rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("Yield (t/ha)")
    ax.set_ylim(0, 12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("(b) Yield by policy across climates")

    # (c) economics
    ax = axes[1, 0]
    for climate in CLIMATES:
        d = data[climate]
        for p in ["threshold", "planner"]:
            profits = [profit(d[p]["yield"], d[p]["water"], wp) for wp in WATER_PRICES]
            style = "o-" if p == "planner" else "s--"
            ax.plot(WATER_PRICES, profits, style, color=POLICY_COLORS[p],
                    label=f"{POLICY_LABELS[p]} ({CLIMATE_LABELS[climate]})", lw=1.6)
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("Water price ($/m³)")
    ax.set_ylabel("Profit ($/ha)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6, loc="best", ncol=2)
    ax.set_title("(c) Profit vs water price (planner vs flood threshold)")

    # (d) rollout accuracy
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from sim.models import MAIZE, LOAM, Field, Zone
    from sim.policies import FixedSchedule
    from sim.harness import run_episode
    from world.dataset import episode_to_arrays
    from world.eval import load_model as lm, rollout as rl
    model, ckpt = lm(os.path.join(RESULTS_DIR, "world_model.pt"))
    model.to("mps")
    field = Field([Zone(name="z1", crop=MAIZE, soil=LOAM, area_ha=2.0)], latitude_deg=9.0, planting_doy=90, season_length=180)
    ep = run_episode(field, 0, FixedSchedule(mm=20, interval_days=7))
    feat, tgt = episode_to_arrays(ep, "z1")
    preds = rl(model, ckpt, ep, "z1", 30, "mps")
    start = max(1, min(16, len(feat) - 30 - 1))
    actual = tgt[start:start + 30]
    ax = axes[1, 1]
    days = np.arange(30)
    ax.plot(days, actual[:, 0], "o-", color="#1f77b4", lw=1.8, label="Ground truth (swc)")
    ax.plot(days, preds[:, 0], "s--", color="#d62728", lw=1.8, label="World model (swc)")
    ax.set_xlabel("Day of rollout")
    ax.set_ylabel("Soil water content")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("(d) World model 30-day soil-water rollout")

    fig.suptitle("Precision irrigation with a learned world model", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(RESULTS_DIR, "fig_summary.png"), dpi=150)
    plt.close(fig)


def main():
    fig1_budget_curve()
    print("fig1 done")
    fig2_policy_compare()
    print("fig2 done")
    fig3_economics()
    print("fig3 done")
    fig4_rollout()
    print("fig4 done")
    fig_summary()
    print("fig_summary done")
    print("\nFigures saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
import json
import os
import sys

sys.path.insert(0, "/var/folders/38/pdgh04b14338wjbvmspdhzp00000gn/T/opencode/pydeps")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results"


def main():
    with open(os.path.join(RESULTS_DIR, "budget_curve.json")) as f:
        data = json.load(f)

    budgets = [b if b != 99999 else None for b in data["budgets"]]
    yield_t = data["yield"]
    water = data["water"]

    # plot yield vs budget (the response curve)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    x = [0 if b is None else b for b in budgets]

    ax1.plot(x, yield_t, "o-", color="#1f77b4", lw=2.5, ms=8, label="Yield")
    ax1.set_xlabel("Irrigation budget (mm)")
    ax1.set_ylabel("Yield (t/ha)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_ylim(0, 12)
    ax1.axhline(11.0, color="gray", ls="--", lw=1, alpha=0.6)
    ax1.text(20, 11.1, "max yield = 11 t/ha", color="gray", fontsize=9)

    # annotate water actually used under each budget
    for xi, wi, yi in zip(x, water, yield_t):
        if xi is not None:
            ax1.annotate(f"used {wi:.0f}mm", (xi, yi), textcoords="offset points",
                         xytext=(0, 10), fontsize=8, ha="center", color="#333")

    # highlight the knee (300->500mm region)
    ax1.axvspan(300, 500, color="#ff7f0e", alpha=0.12)
    ax1.text(400, 0.6, "knee: fastest yield gain\nper mm of water", fontsize=9,
             ha="center", color="#d97706")

    ax1.set_title("Maize yield vs irrigation water budget (world-model planner)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="center right")

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "yield_water_curve.png")
    fig.savefig(out, dpi=150)
    print("saved:", out)


if __name__ == "__main__":
    main()
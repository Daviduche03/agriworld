import json
import os
import sys

sys.path.insert(0, "/var/folders/38/pdgh04b14338wjbvmspdhzp00000gn/T/opencode/pydeps")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = "/Users/apple/Documents/code/python/pytorch-research/agriworld/results"

CONDITIONS = ["normal_rain", "drought", "sandy_soil", "clay_soil", "heavy_rain"]
LABELS = {
    "normal_rain": "Normal rainfall",
    "drought": "Drought",
    "sandy_soil": "Sandy soil",
    "clay_soil": "Clay soil",
    "heavy_rain": "Heavy rainfall",
}
COLORS = {
    "normal_rain": "#1f77b4",
    "drought": "#d62728",
    "sandy_soil": "#ff7f0e",
    "clay_soil": "#2ca02c",
    "heavy_rain": "#9467bd",
}


def main():
    fig, ax = plt.subplots(figsize=(9, 6))
    opts = {}
    for c in CONDITIONS:
        with open(os.path.join(RESULTS_DIR, f"curve_{c}.json")) as f:
            d = json.load(f)
        budgets = d["budgets"]
        yield_t = d["yield"]
        opt = d["optimal"]
        opts[c] = opt
        ax.plot(budgets, yield_t, "o-", lw=2.2, ms=6, color=COLORS[c], label=LABELS[c])
        # mark optimal point
        if opt is not None:
            yi = yield_t[budgets.index(opt)]
            ax.annotate(f"{opt}mm", (opt, yi), textcoords="offset points",
                        xytext=(0, 8), fontsize=8, ha="center", color=COLORS[c])

    ax.set_xlabel("Irrigation budget (mm)")
    ax.set_ylabel("Yield (t/ha)")
    ax.set_title("Yield-water response curves across conditions\n(does the optimal irrigation point move?)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "yield_water_curves_all.png")
    fig.savefig(out, dpi=150)
    print("saved:", out)

    print("\nOptimal irrigation budget by condition:")
    for c in CONDITIONS:
        print(f"  {LABELS[c]:<16} -> {opts[c]} mm")


if __name__ == "__main__":
    main()
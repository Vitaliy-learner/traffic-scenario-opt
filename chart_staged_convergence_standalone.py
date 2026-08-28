# chart_staged_convergence_standalone.py
#
# Standalone script: chart "Convergence of staged optimization across 5
# pattern types (1000 iterations each), 3 scenarios".
#
# Expects these files in the current directory:
#   runs_staged_morning_scenario{1,2,3}.jsonl
#   runs_staged_evening_scenario{1,2,3}.jsonl
#   runs_staged_grechani_scenario{1,2,3}.jsonl
#   runs_staged_all_scenario{1,2,3}.jsonl
#   runs_staged_random_scenario{1,2,3}.jsonl
# each line — JSON {"values": [...], "score": <CO2 mg>}
#
# Output: opens the chart in a window (plt.show()), saves nothing to disk.

import json

import matplotlib.pyplot as plt

# =========================================================
# PALETTE
# =========================================================

SURFACE       = "#fcfcfb"
INK_PRIMARY   = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED     = "#898781"
GRIDLINE      = "#e1e0d9"
BASELINE      = "#c3c2b7"

SLOT_BLUE   = "#2a78d6"
SLOT_ORANGE = "#eb6834"
SLOT_AQUA   = "#1baf7a"
SLOT_YELLOW = "#eda100"
SLOT_VIOLET = "#4a3aa7"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_SECONDARY,
    "text.color": INK_PRIMARY,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "grid.color": GRIDLINE,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 11,
})

# =========================================================
# CHART
# =========================================================

def chart_staged_convergence():
    types = ["morning", "evening", "grechani", "all", "random"]

    type_colors = {
        "morning":  SLOT_AQUA,
        "evening":  SLOT_BLUE,
        "grechani": SLOT_ORANGE,
        "all":      SLOT_YELLOW,
        "random":   SLOT_VIOLET,
    }
    type_labels = {
        "morning": "Morning",
        "evening": "Evening",
        "grechani": "Grechany",
        "all": "Mixed",
        "random": "Random",
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=200, sharey=True)

    for ax, scenario in zip(axes, (1, 2, 3)):
        for t in types:
            history = []
            fn = f"runs_staged_{t}_scenario{scenario}.jsonl"
            with open(fn, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        history.append(row["score"])
                    except Exception:
                        pass

            if not history:
                continue

            base = history[0]
            best = float("inf")
            best_so_far = []
            for score in history:
                best = min(best, score)
                best_so_far.append(best)

            trials = list(range(1, len(best_so_far) + 1))
            pct = [(v - base) / base * 100 for v in best_so_far]

            ax.plot(trials, pct, color=type_colors[t], linewidth=1.8, label=type_labels[t])

        ax.set_title(f"Scenario {scenario}", fontsize=11.5, color=INK_PRIMARY)
        ax.set_xlabel("Iteration")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=0.7, zorder=0)

    axes[0].set_ylabel("Best result, % from stage start")
    axes[0].legend(
        loc="lower left",
        frameon=True,
        facecolor=SURFACE,
        edgecolor=BASELINE,
        fontsize=8.5,
    )

    fig.suptitle(
        "Convergence of staged optimization across 5 pattern types (1000 iterations each)",
        fontsize=12.5,
        color=INK_PRIMARY,
    )
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    chart_staged_convergence()

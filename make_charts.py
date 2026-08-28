# make_charts.py
#
# Final charts for Section 2, built from the finished data
# (1000 iterations per search, 3 scenarios).

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================================================
# PALETTE (dataviz skill reference palette)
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

DIVERGE_BLUE = "#2a78d6"
DIVERGE_RED  = "#e34948"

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
# CHART 1 — replication across 3 scenarios: unified vs staged
# =========================================================

def chart_replication():
    scenarios = ["Scenario 1", "Scenario 2", "Scenario 3"]
    unified = [67173875588, 67541198904, 67552637180]
    staged  = [66833148849, 67264915111, 67224847203]

    x = range(len(scenarios))
    width = 0.32

    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
    bars1 = ax.bar([i - width/2 for i in x], [v/1e9 for v in unified], width,
                    color=SLOT_AQUA, label="Unified configuration", zorder=3)
    bars2 = ax.bar([i + width/2 for i in x], [v/1e9 for v in staged], width,
                    color=SLOT_BLUE, label="Staged configuration", zorder=3)

    for bars, values in [(bars1, unified), (bars2, staged)]:
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                     f"{v/1e9:.3f}", ha="center", va="bottom", fontsize=8.5, color=INK_PRIMARY)

    pct = [(s - u) / u * 100 for u, s in zip(unified, staged)]
    for i, p in enumerate(pct):
        ax.annotate(f"{p:+.2f}%", xy=(i, max(unified[i], staged[i])/1e9 + 0.09),
                    ha="center", fontsize=10, color=INK_SECONDARY, fontweight="bold")

    ax.set_xticks(list(x))
    ax.set_xticklabels(scenarios)
    ax.set_ylabel("CO₂, billion mg")
    ax.set_ylim(66.5, 68.0)
    ax.set_title("Replication of the effect across three independent scenarios:\nthe staged configuration consistently beats the unified one",
                 fontsize=12, color=INK_PRIMARY, pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.7, zorder=0)
    ax.legend(loc="upper left", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig("docs/chart_replication.png", facecolor=SURFACE)
    plt.close(fig)


# =========================================================
# CHART 2 — BO convergence (unified), 3 scenarios overlaid
# =========================================================

def chart_convergence():
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
    colors = {1: SLOT_AQUA, 2: SLOT_BLUE, 3: SLOT_ORANGE}

    for s in (1, 2, 3):
        history = []
        with open(f"runs_sumo_scenario{s}.jsonl", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    history.append(row["score"])
                except Exception:
                    pass

        base = history[0]
        best = float("inf")
        best_so_far = []
        for score in history:
            best = min(best, score)
            best_so_far.append(best)

        trials = list(range(1, len(best_so_far) + 1))
        pct = [(v - base) / base * 100 for v in best_so_far]

        ax.plot(trials, pct, color=colors[s], linewidth=2, zorder=3, label=f"Scenario {s}")

    ax.set_xlabel("Bayesian Optimization iteration number")
    ax.set_ylabel("Best result, % from search start")
    ax.set_title("BO convergence (unified configuration) — 1000 iterations, 3 scenarios",
                  fontsize=12, color=INK_PRIMARY, pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.7, zorder=0)
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig("docs/chart_convergence.png", facecolor=SURFACE)
    plt.close(fig)


# =========================================================
# CHART 3 — CO2 across 17 segments (Scenario 1), diverging bar with labels
# =========================================================

STAGE_LABELS = {
    "morning": "Morning", "evening": "Evening", "grechani": "Grechany",
    "all": "Mixed", "random1": "Random #1", "random2": "Random #2",
    "random3": "Random #3", "random4": "Random #4",
}


def load_segment_rows(scenario: int):
    with open(f"segments_s{scenario}.json", encoding="utf-8") as f:
        d = json.load(f)
    rows = []
    for seg, u, s in zip(d["segments"], d["unified_by_seg"], d["staged_by_seg"]):
        t = f"{seg['start'] // 3600:02d}:{(seg['start'] % 3600) // 60:02d}"
        pct = (s - u) / u * 100
        rows.append((STAGE_LABELS[seg["stage"]], t, pct, u, s))
    return rows


def chart_segments():
    rows = load_segment_rows(1)

    labels = [f"{stage} ({t})" for stage, t, _, _, _ in rows]
    values = [v for _, _, v, _, _ in rows]
    colors = [DIVERGE_RED if v > 0 else DIVERGE_BLUE for v in values]

    fig, ax = plt.subplots(figsize=(13, 6), dpi=200)
    x = range(len(rows))
    ax.bar(x, values, color=colors, width=0.6, zorder=3)

    ax.axhline(0, color=INK_MUTED, linewidth=1)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8.5, color=INK_SECONDARY, rotation=40, ha="right")
    ax.set_ylabel("Staged vs unified, % CO₂ difference")
    ax.set_title(
        "Scenario 1 — CO₂ across 17 time segments: staged configuration vs unified\n"
        "negative = staged is better, positive = unified is better",
        fontsize=11.5, color=INK_PRIMARY, pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.7, zorder=0)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=DIVERGE_BLUE, label="Staged is better"),
        plt.Rectangle((0, 0), 1, 1, color=DIVERGE_RED, label="Unified is better"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig("docs/chart_segments.png", facecolor=SURFACE)
    plt.close(fig)


# =========================================================
# CHART 4 — staged optimization convergence, 5 types x 3 scenarios
# =========================================================

def chart_staged_convergence():
    types = ["morning", "evening", "grechani", "all", "random"]
    type_colors = {
        "morning":  SLOT_AQUA,
        "evening":  SLOT_BLUE,
        "grechani": SLOT_ORANGE,
        "all":      SLOT_YELLOW,
        "random":   "#4a3aa7",
    }
    type_labels = {
        "morning": "Morning", "evening": "Evening", "grechani": "Grechany",
        "all": "Mixed", "random": "Random",
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=200, sharey=True)

    for ax, s in zip(axes, (1, 2, 3)):
        for t in types:
            history = []
            with open(f"runs_staged_{t}_scenario{s}.jsonl", encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        history.append(row["score"])
                    except Exception:
                        pass

            base = history[0]
            best = float("inf")
            best_so_far = []
            for score in history:
                best = min(best, score)
                best_so_far.append(best)

            trials = list(range(1, len(best_so_far) + 1))
            pct = [(v - base) / base * 100 for v in best_so_far]
            ax.plot(trials, pct, color=type_colors[t], linewidth=1.8, label=type_labels[t])

        ax.set_title(f"Scenario {s}", fontsize=11.5, color=INK_PRIMARY)
        ax.set_xlabel("Iteration")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=0.7, zorder=0)

    axes[0].set_ylabel("Best result, % from stage start")
    axes[0].legend(loc="lower left", frameon=True, facecolor=SURFACE, edgecolor=BASELINE, fontsize=8.5)
    fig.suptitle("Convergence of staged optimization across 5 pattern types (1000 iterations each)",
                 fontsize=12.5, color=INK_PRIMARY)
    fig.tight_layout()
    fig.savefig("docs/chart_staged_convergence.png", facecolor=SURFACE)
    plt.close(fig)


# =========================================================
# CHART 5 — timeline of stage order across the 3 scenarios
# =========================================================

def chart_timelines():
    def h(hours):
        return hours

    stage_colors = {
        "morning":  SLOT_AQUA,
        "evening":  SLOT_BLUE,
        "grechani": SLOT_ORANGE,
        "all":      SLOT_YELLOW,
        "random":   "#4a3aa7",
    }
    stage_labels = {
        "morning": "Morning", "evening": "Evening", "grechani": "Grechany",
        "all": "Mixed", "random": "Random",
    }

    def norm(stage):
        return "random" if stage.startswith("random") else stage

    schedules = {
        1: [
            (0.00, "morning"), (1.50, "random1"), (2.50, "evening"), (4.00, "grechani"),
            (5.00, "random2"), (6.00, "evening"), (7.00, "grechani"), (8.00, "morning"),
            (9.333, "evening"), (10.667, "random3"), (11.667, "grechani"), (12.667, "evening"),
            (14.00, "morning"), (15.50, "grechani"), (16.50, "all"), (18.00, "grechani"),
            (19.00, "random4"),
        ],
        2: [
            (0.00, "evening"), (1.50, "morning"), (3.00, "grechani"), (4.00, "random3"),
            (5.00, "evening"), (6.00, "morning"), (7.333, "grechani"), (8.333, "random1"),
            (9.333, "evening"), (10.667, "grechani"), (11.667, "all"), (13.167, "random4"),
            (14.167, "grechani"), (15.167, "morning"), (16.667, "random2"), (17.667, "evening"),
            (19.00, "grechani"),
        ],
        3: [
            (0.00, "grechani"), (1.00, "morning"), (2.50, "random2"), (3.50, "evening"),
            (5.00, "grechani"), (6.00, "random1"), (7.00, "evening"), (8.00, "grechani"),
            (9.00, "morning"), (10.333, "random3"), (11.333, "all"), (12.833, "evening"),
            (14.167, "grechani"), (15.167, "random4"), (16.167, "morning"), (17.667, "evening"),
            (19.00, "grechani"),
        ],
    }

    fig, ax = plt.subplots(figsize=(14, 4.2), dpi=200)

    for row, s in enumerate((1, 2, 3)):
        sched = schedules[s]
        for i, (start, stage) in enumerate(sched):
            end = sched[i + 1][0] if i + 1 < len(sched) else 20.0
            color = stage_colors[norm(stage)]
            ax.barh(row, end - start, left=start, height=0.6, color=color,
                    edgecolor=SURFACE, linewidth=1.5, zorder=3)

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Scenario 1", "Scenario 2", "Scenario 3"])
    ax.set_xlim(0, 20)
    ax.set_xticks(range(0, 21, 2))
    ax.set_xlabel("Time, h")
    ax.set_title("Order of stages across the three scenarios (0-20 h)", fontsize=12.5, color=INK_PRIMARY, pad=14)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", linewidth=0.7, zorder=0)
    ax.invert_yaxis()

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, label=stage_labels[k])
        for k, c in stage_colors.items()
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=5, frameon=False, fontsize=9.5)

    fig.tight_layout()
    fig.savefig("docs/chart_timelines.png", facecolor=SURFACE)
    plt.close(fig)


# =========================================================
# CHART 6 — waterfall: initial -> unified -> staged (Scenario 1)
# =========================================================

def chart_waterfall():
    stages = ["Initial\nconfiguration", "Step 1\n(unified)", "Step 2\n(staged)"]
    values = [v / 1e9 for v in (68_829_384_874, 67_173_875_588, 66_833_148_849)]
    deltas = [values[0], values[1] - values[0], values[2] - values[1]]

    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=200)

    running = 0
    colors = [INK_MUTED, SLOT_AQUA, SLOT_BLUE]
    for i, (label, d) in enumerate(zip(stages, deltas)):
        if i == 0:
            bottom = 0
            height = d
        else:
            bottom = running + d if d < 0 else running
            height = abs(d)
        ax.bar(i, height, bottom=bottom, color=colors[i], width=0.55, zorder=3)
        running += d

        top_y = max(bottom + height, running) + 0.025
        if i == 0:
            ax.text(i, top_y, f"{values[0]:.3f} bn", ha="center", fontsize=9.5, color=INK_PRIMARY)
        else:
            pct = d / values[i - 1] * 100
            ax.text(i, top_y, f"{values[i]:.3f} bn\n({pct:+.2f}%)", ha="center", fontsize=9.5, color=INK_PRIMARY)

    for i in range(len(stages) - 1):
        y = values[i]
        ax.plot([i + 0.275, i + 1 - 0.275], [y, y], color=BASELINE, linewidth=1, linestyle=":", zorder=2)

    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stages)
    ax.set_ylabel("CO₂, billion mg")
    ax.set_ylim(66.3, 69.3)
    ax.set_title("Scenario 1 — step-by-step optimization contribution", fontsize=12.5, color=INK_PRIMARY, pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.7, zorder=0)

    fig.tight_layout()
    fig.savefig("docs/chart_waterfall.png", facecolor=SURFACE)
    plt.close(fig)


# =========================================================
# CHART 7 — contribution by pattern type, 3 scenarios
# =========================================================

def chart_contribution():
    types = ["morning", "evening", "grechani", "all", "random"]
    type_labels = {
        "morning": "Morning", "evening": "Evening", "grechani": "Grechany",
        "all": "Mixed", "random": "Random",
    }
    scenario_colors = {1: SLOT_AQUA, 2: SLOT_BLUE, 3: SLOT_ORANGE}

    data = {}
    for s in (1, 2, 3):
        data[s] = {}
        for t in types:
            history = []
            with open(f"runs_staged_{t}_scenario{s}.jsonl", encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        history.append(row["score"])
                    except Exception:
                        pass
            base = history[0]
            best = min(history)
            data[s][t] = (best - base) / base * 100

    x = range(len(types))
    width = 0.26

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
    for j, s in enumerate((1, 2, 3)):
        offsets = [xi + (j - 1) * width for xi in x]
        values = [data[s][t] for t in types]
        ax.bar(offsets, values, width, color=scenario_colors[s], label=f"Scenario {s}", zorder=3)

    ax.set_xticks(list(x))
    ax.set_xticklabels([type_labels[t] for t in types])
    ax.set_ylabel("Improvement relative to stage start, %")
    ax.axhline(0, color=INK_MUTED, linewidth=1)
    ax.set_title("Contribution of each pattern type to the staged optimization", fontsize=12.5, color=INK_PRIMARY, pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.7, zorder=0)
    ax.legend(loc="lower left", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig("docs/chart_contribution.png", facecolor=SURFACE)
    plt.close(fig)


# =========================================================
# CHART 8 — convergence speed (iterations to reach 90%/99% of the improvement)
# =========================================================

def chart_convergence_speed():
    types = ["morning", "evening", "grechani", "all", "random"]
    type_labels = {
        "morning": "Morning", "evening": "Evening", "grechani": "Grechany",
        "all": "Mixed", "random": "Random",
    }

    rows_90 = []
    rows_99 = []
    row_labels = []

    for s in (1, 2, 3):
        for t in types:
            history = []
            with open(f"runs_staged_{t}_scenario{s}.jsonl", encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        history.append(row["score"])
                    except Exception:
                        pass

            base = history[0]
            best_final = min(history)
            total_improve = base - best_final

            if total_improve <= 0:
                rows_90.append(None)
                rows_99.append(None)
                row_labels.append(f"{type_labels[t]}\nS{s}")
                continue

            best = float("inf")
            it_90 = it_99 = None
            for i, score in enumerate(history, start=1):
                best = min(best, score)
                frac = (base - best) / total_improve
                if it_90 is None and frac >= 0.90:
                    it_90 = i
                if it_99 is None and frac >= 0.99:
                    it_99 = i
            rows_90.append(it_90)
            rows_99.append(it_99)
            row_labels.append(f"{type_labels[t]}\nS{s}")

    x = range(len(row_labels))
    fig, ax = plt.subplots(figsize=(15, 5.2), dpi=200)
    ax.bar(x, [v if v else 0 for v in rows_99], color=SLOT_YELLOW, width=0.6, label="To 99% of improvement", zorder=2)
    ax.bar(x, [v if v else 0 for v in rows_90], color=SLOT_BLUE, width=0.6, label="To 90% of improvement", zorder=3)

    for i, v in enumerate(rows_90):
        if v is None:
            ax.text(i, 15, "—", ha="center", fontsize=9, color=INK_MUTED)

    ax.set_xticks(list(x))
    ax.set_xticklabels(row_labels, fontsize=8)
    ax.set_ylabel("Iteration number")
    ax.set_title("How many iterations it takes to reach 90%/99% of the final improvement",
                 fontsize=12.5, color=INK_PRIMARY, pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.7, zorder=0)
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig("docs/chart_convergence_speed.png", facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    chart_replication()
    chart_convergence()
    chart_segments()
    chart_staged_convergence()
    chart_timelines()
    chart_waterfall()
    chart_contribution()
    chart_convergence_speed()
    print("done")


# =========================================================
# CHART 9 — chronological, hourly CO2 (Scenario 1 and 2)
# =========================================================

def chart_hourly():
    import json

    with open("hourly_s1.json", encoding="utf-8") as f:
        s1 = json.load(f)
    with open("hourly_s2.json", encoding="utf-8") as f:
        s2 = json.load(f)

    hours = list(range(1, 21))

    color_s1 = SLOT_AQUA
    color_s2 = SLOT_ORANGE

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=200)

    def cumsum(values):
        out = []
        running = 0.0
        for v in values:
            running += v
            out.append(running)
        return out

    ax.plot(hours, [v / 1e9 for v in cumsum(s1["unified"])], color=color_s1, linewidth=1.1,
            linestyle="--", label="Scenario 1, unified")
    ax.plot(hours, [v / 1e9 for v in cumsum(s1["staged"])], color=color_s1, linewidth=1.1,
            linestyle="-", label="Scenario 1, staged")
    ax.plot(hours, [v / 1e9 for v in cumsum(s2["unified"])], color=color_s2, linewidth=1.1,
            linestyle="--", label="Scenario 2, unified")
    ax.plot(hours, [v / 1e9 for v in cumsum(s2["staged"])], color=color_s2, linewidth=1.1,
            linestyle="-", label="Scenario 2, staged")

    ax.set_xlabel("Simulation hour")
    ax.set_ylabel("Cumulative CO₂, billion mg")
    ax.set_xticks(hours)
    ax.set_title("Cumulative CO₂ from the start of the simulation: unified vs staged, Scenario 1 and 2",
                  fontsize=12.5, color=INK_PRIMARY, pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.7, zorder=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False, fontsize=9.5)

    fig.tight_layout()
    fig.savefig("docs/chart_hourly.png", facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    chart_hourly()


# =========================================================
# CHART 10 — cumulative savings (unified-staged) by hour, 3 panels
# =========================================================

def chart_hourly_diff():
    hours = list(range(1, 21))
    colors = {1: SLOT_AQUA, 2: SLOT_ORANGE, 3: "#4a3aa7"}

    def cumsum(values):
        out = []
        running = 0.0
        for v in values:
            running += v
            out.append(running)
        return out

    def savings(data):
        u = cumsum(data["unified"])
        s = cumsum(data["staged"])
        return [(ui - si) / 1e6 for si, ui in zip(s, u)]  # million mg, positive = staged is better

    for s in (1, 2, 3):
        with open(f"hourly_s{s}.json", encoding="utf-8") as f:
            data = json.load(f)
        sav = savings(data)

        fig, ax = plt.subplots(figsize=(7.2, 5), dpi=200)
        ax.axhline(0, color=INK_MUTED, linewidth=1)
        ax.plot(hours, sav, color=colors[s], linewidth=1.8, marker="o", markersize=3.6)
        ax.fill_between(hours, sav, 0, color=colors[s], alpha=0.10)

        ax.set_title(f"Scenario {s} — cumulative savings of staged over unified",
                     fontsize=12, color=INK_PRIMARY, pad=14)
        ax.set_xlabel("Simulation hour")
        ax.set_ylabel("Cumulative savings, million mg CO₂\n(higher = staged is better)")
        ax.set_xticks(hours[::2])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=0.7, zorder=0)

        fig.tight_layout()
        fig.savefig(f"docs/chart_hourly_diff_s{s}.png", facecolor=SURFACE)
        plt.close(fig)


if __name__ == "__main__":
    chart_hourly_diff()

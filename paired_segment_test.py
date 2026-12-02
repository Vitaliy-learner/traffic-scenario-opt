# paired_segment_test.py
#
# Statistical significance check for the difference between Step 1
# (unified configuration) and Step 2 (staged configurations) — variant 3:
# a paired test over the 17 SCHEDULE time segments.
#
# Both configurations are run once through
# run_full_scenario_with_phases on scenarios/scenario1 (the same pipeline).
# From each run's tripinfo, every vehicle's CO2 is assigned to a
# segment by its departure time (depart) — trip duration (minutes) is
# orders of magnitude smaller than a segment's duration (an hour or
# more), so this approximation is acceptable. This gives 17 paired
# observations (unified CO2 in segment i, staged CO2 in the same
# segment i), from which we compute a paired t-test and a Wilcoxon
# signed-rank test.

import json
import os
import shutil
import xml.etree.ElementTree as ET

from scipy import stats

from run_full_scenario import SCHEDULE, run_full_scenario_with_phases
from sumo_runner import BASE_DIR, SIMULATION_TIME_LIMIT

WORK_DIR = os.path.join("scenarios", "scenario1")

STAGE_MAP = {
    "morning":  "morning",
    "evening":  "evening",
    "grechani": "grechani",
    "all":      "all",
    "random1":  "random",
    "random2":  "random",
    "random3":  "random",
    "random4":  "random",
}

# =========================================================
# CONFIGURATIONS
# =========================================================

def load_unified_phases() -> dict[str, list[int]]:
    with open(os.path.join(BASE_DIR, "best_phases.json"), encoding="utf-8") as f:
        data = json.load(f)
    values = data["values"]
    return {stage: values for stage in STAGE_MAP}


def load_staged_phases() -> dict[str, list[int]]:
    with open(os.path.join(BASE_DIR, "best_phases_staged.json"), encoding="utf-8") as f:
        data = json.load(f)
    by_type = data["phases"]  # morning/evening/grechani/all/random
    return {
        stage: by_type[stage_type]
        for stage, stage_type in STAGE_MAP.items()
    }


# =========================================================
# SEGMENTS (from SCHEDULE + end of scenario)
# =========================================================

def build_segments() -> list[tuple[int, int, str]]:
    segments = []
    for i, (start, stage) in enumerate(SCHEDULE):
        end = SCHEDULE[i + 1][0] if i + 1 < len(SCHEDULE) else SIMULATION_TIME_LIMIT
        segments.append((start, end, stage))
    return segments


# =========================================================
# PARSE TRIPINFO -> CO2 PER SEGMENT
# =========================================================

def co2_by_segment(tripinfo_file: str, segments: list[tuple[int, int, str]]) -> list[float]:
    sums = [0.0] * len(segments)

    context = ET.iterparse(tripinfo_file, events=("end",))

    for _, elem in context:
        if elem.tag != "tripinfo":
            continue

        depart = float(elem.get("depart"))
        emissions = elem.find("emissions")
        co2 = 0.0
        if emissions is not None:
            co2 = float(emissions.get("CO2_abs") or 0.0)

        for i, (start, end, _stage) in enumerate(segments):
            if start <= depart < end:
                sums[i] += co2
                break
        else:
            # departed exactly at SIMULATION_TIME_LIMIT or later — count into the last segment
            sums[-1] += co2

        elem.clear()

    return sums


# =========================================================
# RUN ONE CONFIGURATION + SAVE TRIPINFO
# =========================================================

def run_and_capture(label: str, phases: dict[str, list[int]]) -> tuple[float, str]:
    print(f"\n{'=' * 60}")
    print(f"RUN: {label}")
    print(f"{'=' * 60}")

    co2 = run_full_scenario_with_phases(phases, sumo_dir=WORK_DIR)

    src = os.path.join(BASE_DIR, WORK_DIR, "osm.khm.output.tripinfo.xml")
    dst = os.path.join(BASE_DIR, f"tripinfo_{label}.xml")
    shutil.copyfile(src, dst)

    print(f"[{label}] CO2 total: {co2:.2f}")
    print(f"[{label}] tripinfo saved to: {dst}")

    return co2, dst


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    segments = build_segments()

    print(f"Segments: {len(segments)}")
    for start, end, stage in segments:
        print(f"  [{start:6d}-{end:6d}]  {stage}")

    unified_phases = load_unified_phases()
    staged_phases  = load_staged_phases()

    unified_co2_total, unified_tripinfo = run_and_capture("unified", unified_phases)
    staged_co2_total,  staged_tripinfo  = run_and_capture("staged",  staged_phases)

    unified_by_seg = co2_by_segment(unified_tripinfo, segments)
    staged_by_seg  = co2_by_segment(staged_tripinfo, segments)

    print(f"\n{'=' * 90}")
    print(f"{'segment':>3} {'stage':<10} {'range':>15} {'unified CO2':>16} {'staged CO2':>16} {'diff':>14} {'diff %':>8}")
    print(f"{'=' * 90}")

    for i, (start, end, stage) in enumerate(segments):
        u = unified_by_seg[i]
        s = staged_by_seg[i]
        diff = s - u
        pct = (diff / u * 100) if u else 0.0
        print(f"{i:>3} {stage:<10} {start:>6}-{end:<6} {u:>16.1f} {s:>16.1f} {diff:>14.1f} {pct:>7.2f}%")

    print(f"{'=' * 90}")
    print(f"{'TOTAL (segments)':<15} {'':>16} {sum(unified_by_seg):>16.1f} {sum(staged_by_seg):>16.1f}")
    print(f"{'TOTAL (run)':<15} {'':>16} {unified_co2_total:>16.1f} {staged_co2_total:>16.1f}")

    # =========================================================
    # STATISTICAL TESTS
    # =========================================================

    diffs = [s - u for u, s in zip(unified_by_seg, staged_by_seg)]

    t_stat, t_p = stats.ttest_rel(staged_by_seg, unified_by_seg)
    try:
        w_stat, w_p = stats.wilcoxon(staged_by_seg, unified_by_seg)
    except ValueError as e:
        w_stat, w_p = None, None
        print(f"\nWilcoxon failed: {e}")

    mean_diff = sum(diffs) / len(diffs)
    sd_diff = (sum((d - mean_diff) ** 2 for d in diffs) / (len(diffs) - 1)) ** 0.5
    cohens_dz = mean_diff / sd_diff if sd_diff else float("nan")

    print(f"\n{'=' * 60}")
    print("STATISTICAL TEST: staged vs unified, N=17 paired segments")
    print(f"{'=' * 60}")
    print(f"Mean diff (staged - unified): {mean_diff:.1f} mg  ({mean_diff / (sum(unified_by_seg)/len(unified_by_seg)) * 100:.2f}% of avg segment CO2)")
    print(f"SD of diff:                   {sd_diff:.1f} mg")
    print(f"Cohen's dz (paired):           {cohens_dz:.3f}")
    print(f"Paired t-test:                 t={t_stat:.3f}, p={t_p:.4f}")
    if w_p is not None:
        print(f"Wilcoxon signed-rank:          W={w_stat:.3f}, p={w_p:.4f}")

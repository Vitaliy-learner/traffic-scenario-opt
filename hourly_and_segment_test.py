# hourly_and_segment_test.py
#
# 4 full runs (Scenario 1/2 x unified/staged), reusing the VERIFIED
# run_full_scenario_with_phases function (to avoid repeating the bug
# from the previous attempt for Scenario 2/3). SCHEDULE is swapped at
# the module level before each specific scenario's run.
#
# Output:
#  - tripinfo_s{1,2}_{unified,staged}.xml
#  - hourly_s{1,2}_{unified,staged}.json  (CO2 over 20 hourly bins)
#  - segments_s2.json  (CO2 over the 17 pattern segments of Scenario 2, for the table)

import json
import os
import shutil
import xml.etree.ElementTree as ET

import run_full_scenario as rfs
from sumo_runner import BASE_DIR, SIMULATION_TIME_LIMIT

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


def h(hours):
    return int(hours * 3600)


SCHEDULE_S1 = list(rfs.SCHEDULE)  # the original, already-verified schedule

SCHEDULE_S2 = [
    (h(0.00), "evening"),
    (h(1.50), "morning"),
    (h(3.00), "grechani"),
    (h(4.00), "random3"),
    (h(5.00), "evening"),
    (h(6.00), "morning"),
    (h(7.333), "grechani"),
    (h(8.333), "random1"),
    (h(9.333), "evening"),
    (h(10.667), "grechani"),
    (h(11.667), "all"),
    (h(13.167), "random4"),
    (h(14.167), "grechani"),
    (h(15.167), "morning"),
    (h(16.667), "random2"),
    (h(17.667), "evening"),
    (h(19.00), "grechani"),
]

SCENARIOS = {
    1: {
        "sumo_dir": "sumo_scenario1" if os.path.isdir(os.path.join(BASE_DIR, "sumo_scenario1")) else "sumo_full",
        "schedule": SCHEDULE_S1,
        "unified_values": [80, 35, 85, 30, 40, 35, 65, 20, 50, 60, 20, 85, 40, 85, 30, 50, 25, 90, 30, 55, 45],
    },
    2: {
        "sumo_dir": "sumo_scenario2",
        "schedule": SCHEDULE_S2,
        "unified_values": [65, 20, 85, 30, 50, 35, 35, 20, 60, 25, 25, 50, 25, 65, 40, 55, 55, 70, 20, 45, 60],
    },
}


def load_staged_phases(scenario: int) -> dict[str, list[int]]:
    fn = os.path.join(BASE_DIR, f"best_phases_staged_scenario{scenario}.json")
    with open(fn, encoding="utf-8") as f:
        data = json.load(f)
    by_type = data["phases"]
    return {stage: by_type[stage_type] for stage, stage_type in STAGE_MAP.items()}


def co2_per_vehicle(tripinfo_file):
    """Returns a list of (depart_time, co2) for every vehicle."""
    out = []
    context = ET.iterparse(tripinfo_file, events=("end",))
    for _, elem in context:
        if elem.tag != "tripinfo":
            continue
        depart = float(elem.get("depart"))
        emissions = elem.find("emissions")
        co2 = float(emissions.get("CO2_abs") or 0.0) if emissions is not None else 0.0
        out.append((depart, co2))
        elem.clear()
    return out


def bin_hourly(vehicle_data):
    """CO2 over 20 hourly bins (0-1,1-2,...,19-20)."""
    sums = [0.0] * 20
    for depart, co2 in vehicle_data:
        idx = min(int(depart // 3600), 19)
        sums[idx] += co2
    return sums


def bin_by_segments(vehicle_data, segments):
    sums = [0.0] * len(segments)
    for depart, co2 in vehicle_data:
        for i, (start, end, _stage) in enumerate(segments):
            if start <= depart < end:
                sums[i] += co2
                break
        else:
            sums[-1] += co2
    return sums


def build_segments(schedule):
    segments = []
    for i, (start, stage) in enumerate(schedule):
        end = schedule[i + 1][0] if i + 1 < len(schedule) else SIMULATION_TIME_LIMIT
        segments.append((start, end, stage))
    return segments


def run_and_capture(scenario, label, phases_by_stage, sumo_dir):
    co2 = rfs.run_full_scenario_with_phases(phases_by_stage, sumo_dir=sumo_dir)
    src = os.path.join(BASE_DIR, sumo_dir, "osm.khm.output.tripinfo.xml")
    dst = os.path.join(BASE_DIR, f"tripinfo_s{scenario}_{label}.xml")
    shutil.copyfile(src, dst)
    return co2, dst


def main():
    hourly_results = {}

    for scenario, cfg in SCENARIOS.items():
        rfs.SCHEDULE = cfg["schedule"]  # swap the module-level schedule

        unified_phases = {stage: cfg["unified_values"] for stage in STAGE_MAP}
        staged_phases = load_staged_phases(scenario)

        print(f"\n{'#'*70}\n# SCENARIO {scenario} (schedule len={len(cfg['schedule'])}, dir={cfg['sumo_dir']})\n{'#'*70}")

        u_co2, u_trip = run_and_capture(scenario, "unified", unified_phases, cfg["sumo_dir"])
        s_co2, s_trip = run_and_capture(scenario, "staged", staged_phases, cfg["sumo_dir"])

        print(f"SCENARIO {scenario}: unified_total={u_co2:.1f} staged_total={s_co2:.1f}")

        u_vehicles = co2_per_vehicle(u_trip)
        s_vehicles = co2_per_vehicle(s_trip)

        hourly_results[scenario] = {
            "unified": bin_hourly(u_vehicles),
            "staged": bin_hourly(s_vehicles),
            "unified_total": u_co2,
            "staged_total": s_co2,
        }

        with open(os.path.join(BASE_DIR, f"hourly_s{scenario}.json"), "w", encoding="utf-8") as f:
            json.dump(hourly_results[scenario], f, ensure_ascii=False, indent=2)

        if scenario == 2:
            segments = build_segments(cfg["schedule"])
            u_by_seg = bin_by_segments(u_vehicles, segments)
            s_by_seg = bin_by_segments(s_vehicles, segments)
            seg_result = {
                "segments": [{"stage": st, "start": a, "end": b} for a, b, st in segments],
                "unified_by_seg": u_by_seg,
                "staged_by_seg": s_by_seg,
            }
            with open(os.path.join(BASE_DIR, "segments_s2.json"), "w", encoding="utf-8") as f:
                json.dump(seg_result, f, ensure_ascii=False, indent=2)
            print(f"\nSCENARIO 2 segments saved.")

    print("\nALL DONE")


if __name__ == "__main__":
    main()

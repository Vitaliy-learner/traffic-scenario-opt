# run_full_scenario.py
#
# Runs the full 20-hour scenario while switching traffic light phases.
# Can be used as a standalone script or imported from bayes_opt_full.py

import libsumo as traci

import math
import os
import shutil
import xml.etree.ElementTree as ET

from sumo_runner import (
    BASE_DIR,
    TRAFFIC_LIGHTS,
    expected_param_count,
    parse_tripinfo_file,
    print_current_phases,
)

# =========================================================
# SIMULATION SETTINGS
# =========================================================

SIMULATION_TIME_LIMIT = 72000  # 20 hours

# =========================================================
# SWITCH DELAY
# =========================================================

# Number of seconds by which each phase switch is delayed.
# 0   = switch exactly on schedule
# 600 = switch 10 minutes later (to let the previous pattern finish)
SWITCH_DELAY = 0

# =========================================================
# SWITCH SCHEDULE
# =========================================================

def h(hours: float) -> int:
    """Hours -> seconds."""
    return int(hours * 3600)

SCHEDULE = [
    (h(0.00),  "morning"),   # 00:00 - 01:30
    (h(1.50),  "random1"),   # 01:30 - 02:30
    (h(2.50),  "evening"),   # 02:30 - 04:00
    (h(4.00),  "grechani"),  # 04:00 - 05:00
    (h(5.00),  "random2"),   # 05:00 - 06:00
    (h(6.00),  "evening"),   # 06:00 - 07:00
    (h(7.00),  "grechani"),  # 07:00 - 08:00
    (h(8.00),  "morning"),   # 08:00 - 09:20
    (h(9.33),  "evening"),   # 09:20 - 10:40
    (h(10.67), "random3"),   # 10:40 - 11:40
    (h(11.67), "grechani"),  # 11:40 - 12:40
    (h(12.67), "evening"),   # 12:40 - 14:00
    (h(14.00), "morning"),   # 14:00 - 15:30
    (h(15.50), "grechani"),  # 15:30 - 16:30
    (h(16.50), "all"),       # 16:30 - 18:00
    (h(18.00), "grechani"),  # 18:00 - 19:00
    (h(19.00), "random4"),   # 19:00 - 20:00
]

# Scenarios 2 and 3: the same 17 demand segments in a different chronological order.
# SCHEDULE above is the Scenario 1 schedule (kept under this name for compatibility).
SCHEDULE_S2 = [
    (h(0.00),   "evening"),   # 00:00 - 01:30
    (h(1.50),   "morning"),   # 01:30 - 03:00
    (h(3.00),   "grechani"),  # 03:00 - 04:00
    (h(4.00),   "random3"),   # 04:00 - 05:00
    (h(5.00),   "evening"),   # 05:00 - 06:00
    (h(6.00),   "morning"),   # 06:00 - 07:20
    (h(7.333),  "grechani"),  # 07:20 - 08:20
    (h(8.333),  "random1"),   # 08:20 - 09:20
    (h(9.333),  "evening"),   # 09:20 - 10:40
    (h(10.667), "grechani"),  # 10:40 - 11:40
    (h(11.667), "all"),       # 11:40 - 13:10
    (h(13.167), "random4"),   # 13:10 - 14:10
    (h(14.167), "grechani"),  # 14:10 - 15:10
    (h(15.167), "morning"),   # 15:10 - 16:40
    (h(16.667), "random2"),   # 16:40 - 17:40
    (h(17.667), "evening"),   # 17:40 - 19:00
    (h(19.00),  "grechani"),  # 19:00 - 20:00
]

SCHEDULE_S3 = [
    (h(0.00),   "grechani"),  # 00:00 - 01:00
    (h(1.00),   "morning"),   # 01:00 - 02:30
    (h(2.50),   "random2"),   # 02:30 - 03:30
    (h(3.50),   "evening"),   # 03:30 - 05:00
    (h(5.00),   "grechani"),  # 05:00 - 06:00
    (h(6.00),   "random1"),   # 06:00 - 07:00
    (h(7.00),   "evening"),   # 07:00 - 08:00
    (h(8.00),   "grechani"),  # 08:00 - 09:00
    (h(9.00),   "morning"),   # 09:00 - 10:20
    (h(10.333), "random3"),   # 10:20 - 11:20
    (h(11.333), "all"),       # 11:20 - 12:50
    (h(12.833), "evening"),   # 12:50 - 14:10
    (h(14.167), "grechani"),  # 14:10 - 15:10
    (h(15.167), "random4"),   # 15:10 - 16:10
    (h(16.167), "morning"),   # 16:10 - 17:40
    (h(17.667), "evening"),   # 17:40 - 19:00
    (h(19.00),  "grechani"),  # 19:00 - 20:00
]

SCHEDULES = {1: SCHEDULE, 2: SCHEDULE_S2, 3: SCHEDULE_S3}

# =========================================================
# BEST VALUES (for running as a standalone script)
# =========================================================

DEFAULT_PHASES = {
    "morning":  [55, 60, 80, 30, 90, 35, 70, 85, 40, 35, 20, 80, 20, 80, 20, 20, 70, 20, 80, 55, 40],
    "evening":  [65, 35, 65, 20, 55, 30, 40, 20, 90, 20, 20, 40, 55, 55, 50, 80, 35, 85, 20, 70, 30],
    "grechani": [80, 20, 65, 60, 40, 60, 85, 20, 20, 30, 20, 25, 70, 55, 85, 45, 70, 30, 20, 75, 75],
    "all":      [90, 35, 20, 25, 40, 25, 30, 20, 40, 20, 50, 25, 25, 60, 25, 25, 20, 45, 65, 20, 40],
    "random1":  [60, 20, 85, 60, 55, 45, 55, 20, 45, 20, 20, 85, 85, 80, 35, 70, 30, 55, 30, 50, 50],
    "random2":  [20, 20, 75, 45, 75, 30, 40, 20, 85, 20, 20, 20, 65, 85, 50, 90, 25, 60, 25, 20, 90],
    "random3":  [85, 40, 35, 30, 90, 40, 90, 20, 80, 25, 20, 70, 45, 35, 20, 55, 70, 40, 20, 20, 55],
    "random4":  [45, 20, 35, 20, 70, 20, 45, 20, 45, 20, 20, 80, 35, 30, 55, 80, 25, 75, 50, 35, 45],
}

# =========================================================
# APPLY PHASES VIA TraCI
# =========================================================

def apply_phases_via_traci(
    values: list[int],
    stage_name: str = "",
) -> None:
    """
    Changes traffic light phase durations during the simulation via TraCI.
    """
    value_index = 0

    for tls_id, phase_count in TRAFFIC_LIGHTS:
        try:
            programs = traci.trafficlight.getAllProgramLogics(tls_id)

            if not programs:
                print(f"  WARNING: no programs for {tls_id}")
                value_index += phase_count // 2
                continue

            program = programs[0]
            phases  = list(program.phases)

            for phase_index in range(0, phase_count, 2):
                duration = values[value_index]
                phase = phases[phase_index]
                phase.duration = duration
                phase.minDur   = duration
                phase.maxDur   = duration
                value_index += 1

            traci.trafficlight.setProgramLogic(tls_id, program)

            # verification — check every phase of every traffic light
            verified        = traci.trafficlight.getAllProgramLogics(tls_id)[0]
            verified_phases = verified.phases

            mismatch    = False
            check_index = value_index - (phase_count // 2)

            for phase_index in range(0, phase_count, 2):
                expected_dur = values[check_index]
                actual_dur   = verified_phases[phase_index].duration

                if actual_dur != expected_dur:
                    print(
                        f"  MISMATCH [{stage_name}] {tls_id} "
                        f"phase[{phase_index}]: "
                        f"expected={expected_dur} actual={actual_dur}"
                    )
                    mismatch = True

                check_index += 1

            if not mismatch:
                print(
                    f"  OK [{stage_name}] {tls_id} "
                    f"phase[0].duration={verified_phases[0].duration}"
                )

        except Exception as e:
            print(f"  WARNING: failed to update {tls_id}: {e}")
            value_index += phase_count // 2

    # table of current phases after switching
    print_current_phases(values, stage_name)


# =========================================================
# PREPARE NET.XML (initial phases)
# =========================================================

def prepare_net_file(values: list[int], sumo_dir: str) -> None:
    net_file     = os.path.join(BASE_DIR, sumo_dir, "osm.khm.net.xml")
    net_template = os.path.join(BASE_DIR, sumo_dir, "osm.khm.template.net.xml")

    if not os.path.exists(net_template):
        shutil.copyfile(net_file, net_template)

    tree = ET.parse(net_template)
    root = tree.getroot()
    value_index = 0

    for tls_id, phase_count in TRAFFIC_LIGHTS:
        tl_logic = root.find(f".//tlLogic[@id='{tls_id}']")
        if tl_logic is None:
            raise RuntimeError(f"tlLogic not found: {tls_id}")

        phases = tl_logic.findall("phase")

        for phase_index in range(0, phase_count, 2):
            duration = str(values[value_index])
            phases[phase_index].set("duration", duration)
            if "minDur" in phases[phase_index].attrib:
                phases[phase_index].set("minDur", duration)
            if "maxDur" in phases[phase_index].attrib:
                phases[phase_index].set("maxDur", duration)
            value_index += 1

    tree.write(net_file, encoding="UTF-8", xml_declaration=True)


# =========================================================
# CORE — run the simulation with the given phases
# =========================================================

def run_full_scenario_with_phases(
    phases: dict[str, list[int]],
    sumo_dir: str = os.path.join("scenarios", "scenario1"),
    switch_delay: int = SWITCH_DELAY,
    seed: int | None = None,
    speeddev: float | None = None,
    schedule: list[tuple[int, str]] | None = None,
) -> float:
    """
    Runs the full scenario while switching phases.
    phases: dict {stage_name: list_of_values}

    schedule: switching schedule, e.g. SCHEDULES[scenario]; if not given,
    the module-level SCHEDULE (Scenario 1) is used.

    seed/speeddev: if given, enable stochasticity (Monte Carlo over
    seeds), replacing the standard deterministic mode ("--random false",
    "--default.speeddev 0"). If not given, behavior is unchanged.
    """

    sched = SCHEDULE if schedule is None else schedule

    sumo_config   = os.path.join(BASE_DIR, sumo_dir, "osm.khm.sumocfg")
    tripinfo_file = os.path.join(BASE_DIR, sumo_dir, "osm.khm.output.tripinfo.xml")

    # initial phases from net.xml
    first_stage = sched[0][1]
    prepare_net_file(phases[first_stage], sumo_dir)

    print(f"\n[00:00] Initial stage: {first_stage}")
    print_current_phases(phases[first_stage], first_stage)

    if os.path.exists(tripinfo_file):
        os.remove(tripinfo_file)

    if seed is not None:
        random_args = ["--seed", str(seed)]
    else:
        random_args = ["--random", "false"]

    speeddev_value = "0" if speeddev is None else str(speeddev)

    sumo_cmd = [
        "sumo",
        "-c", sumo_config,
        "--no-step-log",   "true",
        "--no-warnings",   "true",
        "--duration-log.disable", "true",
        "--step-length",   "1",
        *random_args,
        "--default.speeddev", speeddev_value,
        "--tripinfo-output", tripinfo_file,
        "--tripinfo-output.write-unfinished", "true",
        "--end", str(SIMULATION_TIME_LIMIT),
    ]

    traci.start(sumo_cmd)

    schedule_index = 1
    current_stage  = sched[0][1]

    try:
        while (
            traci.simulation.getTime() < SIMULATION_TIME_LIMIT
            and traci.simulation.getMinExpectedNumber() > 0
        ):
            current_time = traci.simulation.getTime()

            if (
                schedule_index < len(sched)
                and current_time >= sched[schedule_index][0] + switch_delay
            ):
                next_stage  = sched[schedule_index][1]
                switch_sec  = sched[schedule_index][0] + switch_delay
                hh = int(switch_sec) // 3600
                mm = (int(switch_sec) % 3600) // 60

                print(f"\n[{hh:02d}:{mm:02d}] {current_stage} → {next_stage}"
                      + (f" (delayed +{switch_delay}s)" if switch_delay else ""))

                apply_phases_via_traci(phases[next_stage], next_stage)

                current_stage  = next_stage
                schedule_index += 1

            if current_time % 10000 == 0:
                print(f"  t={current_time:.0f}s")

            traci.simulationStep()

    finally:
        traci.close()

    total_co2 = parse_tripinfo_file(tripinfo_file)
    print(f"TOTAL CO2: {total_co2:.2f}")

    return total_co2


# =========================================================
# RUN AS A STANDALONE SCRIPT
# =========================================================

if __name__ == "__main__":

    print("Running full scenario with best known phases...")
    print("=" * 50)
    print(f"Schedule ({len(SCHEDULE)} stages):")
    for switch_time, stage in SCHEDULE:
        hh = switch_time // 3600
        mm = (switch_time % 3600) // 60
        print(f"  {hh:02d}:{mm:02d}  →  {stage}")
    print("=" * 50)

    co2 = run_full_scenario_with_phases(DEFAULT_PHASES)

    print("\n" + "=" * 50)
    print(f"Result CO2: {co2:.2f}")
    print(f"Baseline:   67,013,490,249.92")
    diff = co2 - 67_013_490_249.92
    pct  = diff / 67_013_490_249.92 * 100
    print(f"Difference: {diff:+.2f} ({pct:+.2f}%)")

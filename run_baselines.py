# run_baselines.py
#
# Two control (non-BO) runs of the full 20-hour scenario (scenarios/scenarioN)
# for comparison with the Bayesian Optimization results:
#
#   fixed    — original OSM phase durations, minDur=maxDur=duration
#              (adaptation disabled, one fixed plan for the whole day)
#   actuated — the same original durations as "duration", but with
#              minDur=20 / maxDur=90 (the same range as in BO) —
#              lets the traffic light actually stretch/shorten a phase
#              depending on traffic (standard SUMO actuated mode)
#
# There is no stage switching here at all: both modes are a single
# unchanged plan/range for the whole scenario (unlike BO, which picks
# separate values for each pattern).

import libsumo as traci

import argparse
import os
import shutil
import xml.etree.ElementTree as ET

from sumo_runner import (
    BASE_DIR,
    SIMULATION_TIME_LIMIT,
    TRAFFIC_LIGHTS,
    get_paths,
    parse_tripinfo_file,
    print_current_phases,
)

def scenario_dir(scenario: int) -> str:
    """Folder of the scenario files, relative to the repository root."""
    return os.path.join("scenarios", f"scenario{scenario}")

# =========================================================
# READ THE ORIGINAL DURATIONS FROM THE PRISTINE TEMPLATE
# =========================================================

def read_original_durations(paths: dict) -> list[int]:
    """
    Original (OSM) durations of the active phases (0,2,4...) — the same
    order as in sumo_runner.rewrite_net_file / BOUNDS.
    """
    net_template = paths["net_template"]
    net_file     = paths["net_file"]

    # the template should already exist from previous BO runs (pristine copy).
    # if not — create it from the current net_file (only if it hasn't been touched yet).
    if not os.path.exists(net_template):
        shutil.copyfile(net_file, net_template)

    tree = ET.parse(net_template)
    root = tree.getroot()

    values = []

    for tls_id, phase_count in TRAFFIC_LIGHTS:
        tl_logic = root.find(f".//tlLogic[@id='{tls_id}']")
        if tl_logic is None:
            raise RuntimeError(f"tlLogic not found: {tls_id}")

        phases = tl_logic.findall("phase")
        if len(phases) < phase_count:
            raise RuntimeError(
                f"{tls_id}: found {len(phases)} phases, expected {phase_count}"
            )

        for phase_index in range(0, phase_count, 2):
            values.append(int(phases[phase_index].get("duration")))

    return values


# =========================================================
# WRITE THE NET FILE
# =========================================================

def write_net_file(
    paths: dict,
    mode: str,
    min_dur: int = 20,
    max_dur: int = 90,
) -> list[int]:
    """
    mode == "fixed"    -> duration = minDur = maxDur = original (no adaptation)
    mode == "actuated" -> duration = original, minDur/maxDur = range (real adaptation)

    Returns the list of original durations (for reference/logging).
    """

    net_template = paths["net_template"]
    net_file     = paths["net_file"]

    if not os.path.exists(net_template):
        shutil.copyfile(net_file, net_template)

    tree = ET.parse(net_template)
    root = tree.getroot()

    original_values = []

    for tls_id, phase_count in TRAFFIC_LIGHTS:
        tl_logic = root.find(f".//tlLogic[@id='{tls_id}']")
        if tl_logic is None:
            raise RuntimeError(f"tlLogic not found: {tls_id}")

        phases = tl_logic.findall("phase")

        for phase_index in range(0, phase_count, 2):
            phase = phases[phase_index]
            duration = int(phase.get("duration"))
            original_values.append(duration)

            if mode == "fixed":
                phase.set("duration", str(duration))
                phase.set("minDur", str(duration))
                phase.set("maxDur", str(duration))
            elif mode == "actuated":
                phase.set("duration", str(duration))
                phase.set("minDur", str(min_dur))
                phase.set("maxDur", str(max_dur))
            else:
                raise ValueError(f"Unknown mode: {mode}")

    tree.write(net_file, encoding="UTF-8", xml_declaration=True)

    return original_values


# =========================================================
# RUN THE SIMULATION (no stage switching — the plan is fixed for the whole run)
# =========================================================

def run_baseline(
    mode: str,
    scenario: int = 1,
    min_dur: int = 20,
    max_dur: int = 90,
    seed: int | None = None,
    speeddev: float | None = None,
) -> float:

    paths = get_paths(scenario_dir(scenario))

    original_values = write_net_file(paths, mode, min_dur, max_dur)

    print(f"\n{'=' * 60}")
    print(f"BASELINE RUN — mode: {mode}, scenario {scenario}")
    if mode == "actuated":
        print(f"minDur={min_dur}  maxDur={max_dur}")
    print(f"{'=' * 60}")
    print_current_phases(original_values, mode)

    if os.path.exists(paths["tripinfo"]):
        os.remove(paths["tripinfo"])

    if seed is not None:
        random_args = ["--seed", str(seed)]
    else:
        random_args = ["--random", "false"]

    speeddev_value = "0" if speeddev is None else str(speeddev)

    sumo_cmd = [
        "sumo",
        "-c", paths["sumo_config"],

        "--no-step-log", "true",
        "--no-warnings", "true",
        "--duration-log.disable", "true",

        "--step-length", "1",

        *random_args,
        "--default.speeddev", speeddev_value,

        "--tripinfo-output", paths["tripinfo"],
        "--tripinfo-output.write-unfinished", "true",

        "--end", str(SIMULATION_TIME_LIMIT),
    ]

    print("\nSTART SUMO")

    traci.start(sumo_cmd)

    try:
        while (
            traci.simulation.getTime() < SIMULATION_TIME_LIMIT
            and traci.simulation.getMinExpectedNumber() > 0
        ):
            if traci.simulation.getTime() % 10000 == 0:
                print(traci.simulation.getTime())

            traci.simulationStep()

    finally:
        traci.close()

    total_co2 = parse_tripinfo_file(paths["tripinfo"])

    print(f"\nRESULT [{mode}] TOTAL CO2: {total_co2:.2f}")

    return total_co2


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=["fixed", "actuated", "both"],
        help="fixed = original durations, no adaptation; "
             "actuated = original durations as target, minDur/maxDur=20/90; "
             "both = run sequentially",
    )
    parser.add_argument("--scenario", type=int, default=1, choices=[1, 2, 3])
    args = parser.parse_args()

    results = {}

    if args.mode in ("fixed", "both"):
        results["fixed"] = run_baseline("fixed", scenario=args.scenario)

    if args.mode in ("actuated", "both"):
        results["actuated"] = run_baseline("actuated", scenario=args.scenario, min_dur=20, max_dur=90)

    print(f"\n{'=' * 60}")
    print(f"SUMMARY (scenario {args.scenario})")
    print(f"{'=' * 60}")
    for mode, co2 in results.items():
        print(f"{mode:>10}: {co2:.2f}")

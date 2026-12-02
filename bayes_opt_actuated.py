# bayes_opt_actuated.py
#
# BO extension: instead of fixed durations (minDur=maxDur=duration,
# as in bayes_opt.py/bayes_opt_staged.py) we search minDur/maxDur
# separately — i.e. BO picks an adaptive (actuated) regime instead of
# a fixed plan.
#
# A single configuration for the whole 20-hour scenario (the equivalent
# of Step 1, without per-pattern staging) — to fairly compare against
# the actuated baseline (minDur=20/maxDur=90 for all), which currently
# beats both steps of the regular BO.
#
# Search space: 42 parameters (21 phases x {minDur, maxDur}). Both are
# sampled independently in [20,90], then the (min, max) of the pair is
# taken — this avoids dynamic bounds in Optuna and always yields a
# valid minDur<=maxDur.

import libsumo  # preload before optuna to avoid a DLL conflict

import json
import os
import shutil
import traceback
import xml.etree.ElementTree as ET

import optuna
from optuna.samplers import TPESampler

import libsumo as traci

from sumo_runner import (
    BASE_DIR,
    SIMULATION_TIME_LIMIT,
    TRAFFIC_LIGHTS,
    expected_param_count,
    get_paths,
    parse_tripinfo_file,
    print_current_phases,
)

# =========================================================
# SETTINGS
# =========================================================

SEED_NO  = 256
SCENARIO = 1                  # 1 | 2 | 3
WORK_DIR = os.path.join("scenarios", f"scenario{SCENARIO}")

N_PARAMS  = expected_param_count()          # 21 phases
N_TRIALS  = 100
PATIENCE  = 40
THRESHOLD = 0.005
N_STARTUP_TRIALS = 15

BOUNDS_LO, BOUNDS_HI = 20, 90

HISTORY_FILE = os.path.join(BASE_DIR, f"runs_actuated_bo_{SEED_NO}.jsonl")
BEST_FILE    = os.path.join(BASE_DIR, "best_phases_actuated_bo.json")

# =========================================================
# STARTING POINT — actuated baseline (20/90 for all)
# =========================================================

def read_original_durations(paths: dict) -> list[int]:
    net_template = paths["net_template"]
    net_file     = paths["net_file"]
    if not os.path.exists(net_template):
        shutil.copyfile(net_file, net_template)
    tree = ET.parse(net_template)
    root = tree.getroot()
    values = []
    for tls_id, phase_count in TRAFFIC_LIGHTS:
        tl_logic = root.find(f".//tlLogic[@id='{tls_id}']")
        phases = tl_logic.findall("phase")
        for phase_index in range(0, phase_count, 2):
            values.append(int(phases[phase_index].get("duration")))
    return values


# =========================================================
# WRITE THE NET FILE: separate minDur/maxDur for each phase
# =========================================================

def write_net_file(paths: dict, min_values: list[int], max_values: list[int]) -> None:
    net_template = paths["net_template"]
    net_file     = paths["net_file"]

    if not os.path.exists(net_template):
        shutil.copyfile(net_file, net_template)

    tree = ET.parse(net_template)
    root = tree.getroot()

    idx = 0
    for tls_id, phase_count in TRAFFIC_LIGHTS:
        tl_logic = root.find(f".//tlLogic[@id='{tls_id}']")
        if tl_logic is None:
            raise RuntimeError(f"tlLogic not found: {tls_id}")
        phases = tl_logic.findall("phase")

        for phase_index in range(0, phase_count, 2):
            phase = phases[phase_index]
            mn, mx = min_values[idx], max_values[idx]
            phase.set("duration", str(mn))
            phase.set("minDur", str(mn))
            phase.set("maxDur", str(mx))
            idx += 1

    tree.write(net_file, encoding="UTF-8", xml_declaration=True)


# =========================================================
# RUN THE SIMULATION (deterministic — same conditions as Step1/Step2/actuated)
# =========================================================

def run_simulation(min_values: list[int], max_values: list[int]) -> float:
    paths = get_paths(WORK_DIR)

    write_net_file(paths, min_values, max_values)

    if os.path.exists(paths["tripinfo"]):
        os.remove(paths["tripinfo"])

    sumo_cmd = [
        "sumo",
        "-c", paths["sumo_config"],
        "--no-step-log", "true",
        "--no-warnings", "true",
        "--duration-log.disable", "true",
        "--step-length", "1",
        "--random", "false",
        "--default.speeddev", "0",
        "--tripinfo-output", paths["tripinfo"],
        "--tripinfo-output.write-unfinished", "true",
        "--end", str(SIMULATION_TIME_LIMIT),
    ]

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

    return parse_tripinfo_file(paths["tripinfo"])


# =========================================================
# HISTORY
# =========================================================

def params_key(min_values: list[int], max_values: list[int]) -> str:
    return ",".join(map(str, min_values)) + "|" + ",".join(map(str, max_values))


def load_history() -> dict[str, float]:
    history = {}
    if not os.path.exists(HISTORY_FILE):
        return history
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                history[params_key(row["min_values"], row["max_values"])] = row["score"]
            except Exception:
                pass
    return history


def save_result(min_values: list[int], max_values: list[int], score: float):
    row = {"min_values": min_values, "max_values": max_values, "score": score}
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


history = load_history()
print(f"Work dir:       {WORK_DIR}")
print(f"History file:   {HISTORY_FILE}")
print(f"Loaded history: {len(history)} runs")

# =========================================================
# EARLY STOPPING
# =========================================================

class EarlyStopping:
    def __init__(self, patience: int, threshold: float):
        self.patience = patience
        self.threshold = threshold
        self.best = float("inf")
        self.no_improve = 0

    def update(self, score: float) -> bool:
        rel = (self.best - score) / abs(self.best) if self.best != float("inf") else float("inf")
        if rel > self.threshold:
            self.best = score
            self.no_improve = 0
            print(f"[EarlyStopping] New best: {self.best:.2f} (improved {rel*100:.3f}%)")
        else:
            self.no_improve += 1
            print(f"[EarlyStopping] No improvement {self.no_improve}/{self.patience} (best: {self.best:.2f})")
        return self.no_improve >= self.patience


early_stopping = EarlyStopping(patience=PATIENCE, threshold=THRESHOLD)
simulation_counter = 0

# =========================================================
# OBJECTIVE
# =========================================================

def objective(trial: optuna.Trial) -> float:
    global simulation_counter

    a_values = [trial.suggest_int(f"a{i}", BOUNDS_LO, BOUNDS_HI, step=5) for i in range(N_PARAMS)]
    b_values = [trial.suggest_int(f"b{i}", BOUNDS_LO, BOUNDS_HI, step=5) for i in range(N_PARAMS)]

    min_values = [min(a, b) for a, b in zip(a_values, b_values)]
    max_values = [max(a, b) for a, b in zip(a_values, b_values)]

    key = params_key(min_values, max_values)
    if key in history:
        print("\nDUPLICATE SKIPPED")
        return history[key]

    print(f"\nSTART trial {trial.number}")
    print(f"  minDur: {min_values[:7]}...")
    print(f"  maxDur: {max_values[:7]}...")

    try:
        score = run_simulation(min_values, max_values)
    except Exception:
        print("SIMULATION FAILED")
        traceback.print_exc()
        raise optuna.exceptions.TrialPruned()

    history[key] = score
    save_result(min_values, max_values, score)
    simulation_counter += 1

    print(f"CO2: {score:.2f}")

    if simulation_counter > N_STARTUP_TRIALS:
        if early_stopping.update(score):
            print(f"\n[EarlyStopping] No improvement for {PATIENCE} iterations. Stopping.")
            trial.study.stop()
    else:
        print(f"[Startup phase] {simulation_counter}/{N_STARTUP_TRIALS}")

    return score

# =========================================================
# MAIN
# =========================================================

def main():
    paths = get_paths(WORK_DIR)
    original = read_original_durations(paths)

    sampler = TPESampler(seed=SEED_NO, n_startup_trials=N_STARTUP_TRIALS)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    if history:
        print(f"Loading {len(history)} historical runs into Optuna...")
        for key, score in history.items():
            min_part, max_part = key.split("|")
            min_values = list(map(int, min_part.split(",")))
            max_values = list(map(int, max_part.split(",")))
            try:
                study.add_trial(
                    optuna.trial.create_trial(
                        params={
                            **{f"a{i}": min_values[i] for i in range(N_PARAMS)},
                            **{f"b{i}": max_values[i] for i in range(N_PARAMS)},
                        },
                        distributions={
                            **{f"a{i}": optuna.distributions.IntDistribution(BOUNDS_LO, BOUNDS_HI, step=5) for i in range(N_PARAMS)},
                            **{f"b{i}": optuna.distributions.IntDistribution(BOUNDS_LO, BOUNDS_HI, step=5) for i in range(N_PARAMS)},
                        },
                        value=score,
                    )
                )
            except Exception:
                pass
        print("Historical runs loaded.")

    # starting point: actuated baseline (minDur=20, maxDur=90 for all)
    start_params = {
        **{f"a{i}": BOUNDS_LO for i in range(N_PARAMS)},
        **{f"b{i}": BOUNDS_HI for i in range(N_PARAMS)},
    }
    study.enqueue_trial(start_params)

    study.optimize(objective, n_trials=N_TRIALS)

    best_a = [study.best_params[f"a{i}"] for i in range(N_PARAMS)]
    best_b = [study.best_params[f"b{i}"] for i in range(N_PARAMS)]
    best_min = [min(a, b) for a, b in zip(best_a, best_b)]
    best_max = [max(a, b) for a, b in zip(best_a, best_b)]

    print("\n" + "=" * 50)
    print("OPTIMIZATION FINISHED")
    print("=" * 50)
    print(f"Total trials: {len(study.trials)}")
    print(f"Best CO2:     {study.best_value:.2f}")
    print(f"Best minDur:  {best_min}")
    print(f"Best maxDur:  {best_max}")

    with open(BEST_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "co2": study.best_value,
            "min_values": best_min,
            "max_values": best_max,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to: {BEST_FILE}")


if __name__ == "__main__":
    main()

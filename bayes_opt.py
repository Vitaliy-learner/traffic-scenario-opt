# bayes_opt.py

import libsumo  # preload before optuna to avoid a DLL conflict

import json
import os
import traceback

import optuna
from optuna.samplers import TPESampler

from sumo_runner import run_simulation, expected_param_count

# =========================================================
# SETTINGS — change here
# =========================================================

SEED_NO  = 256
SCENARIO = 1                  # 1 | 2 | 3
WORK_DIR = os.path.join("scenarios", f"scenario{SCENARIO}")   # folder with the scenario files

# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

HISTORY_FILE = os.path.join(
    BASE_DIR,
    f"runs_sumo_scenario{SCENARIO}_{SEED_NO}.jsonl"
)

# =========================================================
# OPTIMIZATION SETTINGS
# =========================================================

DIRECTION = "minimize"

N_TRIALS = 1000

# =========================================================
# EARLY STOPPING
# =========================================================

PATIENCE              = 1000
IMPROVEMENT_THRESHOLD = 0.01  # 1%
N_STARTUP_TRIALS      = 15

# =========================================================
# BOUNDS
# =========================================================

BOUNDS = [
    (20, 90), (20, 90),
    (20, 90), (20, 90),
    (20, 90), (20, 90),
    (20, 90), (20, 90),

    (20, 90), (20, 90), (20, 90),

    (20, 90), (20, 90),
    (20, 90), (20, 90),
    (20, 90), (20, 90),
    (20, 90), (20, 90),
    (20, 90), (20, 90),
]

# =========================================================
# START VALUES
# =========================================================

START_VALUES = [
    45, 90,
    70, 60,
    30, 30,
    20, 80,

    55, 65, 20,

    90, 80,
    35, 30,
    30, 40,
    55, 50,
    40, 65,
]

# =========================================================
# EARLY STOPPING STATE
# =========================================================

class EarlyStopping:

    def __init__(self, patience: int, threshold: float):
        self.patience   = patience
        self.threshold  = threshold
        self.best       = float("inf")
        self.no_improve = 0

    def update(self, score: float) -> bool:
        relative_improvement = (
            (self.best - score) / abs(self.best)
            if self.best != float("inf")
            else float("inf")
        )

        if relative_improvement > self.threshold:
            self.best       = score
            self.no_improve = 0
            print(
                f"[EarlyStopping] New best: {self.best:.2f} "
                f"(improved {relative_improvement*100:.2f}%)"
            )
        else:
            self.no_improve += 1
            print(
                f"[EarlyStopping] No improvement "
                f"{self.no_improve}/{self.patience} "
                f"(best: {self.best:.2f})"
            )

        return self.no_improve >= self.patience


early_stopping = EarlyStopping(
    patience=PATIENCE,
    threshold=IMPROVEMENT_THRESHOLD,
)

# =========================================================
# HISTORY
# =========================================================

def params_key(values: list[int]) -> str:
    return ",".join(map(str, values))


def load_history() -> dict[str, float]:

    history = {}

    if not os.path.exists(HISTORY_FILE):
        return history

    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                history[params_key(row["values"])] = row["score"]
            except Exception:
                pass

    return history


def save_result(values: list[int], score: float):

    row = {"values": values, "score": score}

    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


history = load_history()

print(f"Work dir:       {WORK_DIR}")
print(f"Seed:           {SEED_NO}")
print(f"History file:   {HISTORY_FILE}")
print(f"Loaded history: {len(history)} runs")

# =========================================================
# OPTUNA HELPERS
# =========================================================

def values_to_params(values: list[int]) -> dict[str, int]:
    return {f"x{i}": values[i] for i in range(len(values))}

# =========================================================
# OBJECTIVE
# =========================================================

simulation_counter = 0


def objective(trial: optuna.Trial) -> float:
    global simulation_counter

    values = [
        trial.suggest_int(f"x{i}", low, high, step=5)
        for i, (low, high) in enumerate(BOUNDS)
    ]

    key = params_key(values)

    if key in history:
        print("\nDUPLICATE SKIPPED:", values)
        return history[key]

    print("\nSTART:", values)

    try:
        score = run_simulation(values, sumo_dir=WORK_DIR)

    except Exception:
        print("SIMULATION FAILED")
        traceback.print_exc()
        raise optuna.exceptions.TrialPruned()

    history[key] = score
    save_result(values, score)
    simulation_counter += 1

    print("CO2:", score)

    if simulation_counter > N_STARTUP_TRIALS:
        if early_stopping.update(score):
            print(
                f"\n[EarlyStopping] No improvement for "
                f"{PATIENCE} iterations. Stopping study."
            )
            trial.study.stop()
    else:
        print(
            f"[Startup phase] {simulation_counter}/{N_STARTUP_TRIALS} "
            f"— early stopping inactive"
        )

    return score

# =========================================================
# MAIN
# =========================================================

def main():

    expected = expected_param_count()
    assert len(BOUNDS) == expected, (
        f"BOUNDS has {len(BOUNDS)} elements, expected {expected}"
    )
    assert len(START_VALUES) == expected, (
        f"START_VALUES has {len(START_VALUES)} elements, expected {expected}"
    )

    sampler = TPESampler(
        seed=SEED_NO,
        n_startup_trials=N_STARTUP_TRIALS,
    )

    study = optuna.create_study(
        direction=DIRECTION,
        sampler=sampler,
    )

    if history:
        print(f"Loading {len(history)} historical runs into Optuna...")
        for key, score in history.items():
            values = list(map(int, key.split(",")))
            try:
                study.add_trial(
                    optuna.trial.create_trial(
                        params=values_to_params(values),
                        distributions={
                            f"x{i}": optuna.distributions.IntDistribution(
                                low=BOUNDS[i][0],
                                high=BOUNDS[i][1],
                                step=5,
                            )
                            for i in range(len(BOUNDS))
                        },
                        value=score,
                    )
                )
            except Exception:
                pass
        print("Historical runs loaded.")

    study.enqueue_trial(values_to_params(START_VALUES))

    study.optimize(objective, n_trials=N_TRIALS)

    best_values = [
        study.best_params[f"x{i}"]
        for i in range(len(BOUNDS))
    ]

    print("\n================================")
    print("OPTIMIZATION FINISHED")
    print("================================")
    print(f"\nWork dir:     {WORK_DIR}")
    print(f"Seed:         {SEED_NO}")
    print(f"Total trials: {len(study.trials)}")
    print(f"Best CO2:     {study.best_value:.2f}")
    print(f"\nBest values:")

    for i, v in enumerate(best_values):
        print(f"  x{i:02d} = {v}")


if __name__ == "__main__":
    main()
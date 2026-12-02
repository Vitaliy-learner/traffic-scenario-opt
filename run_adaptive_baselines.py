# run_adaptive_baselines.py
#
# Two adaptive (non-BO) control runs of a full 20-hour scenario, for
# comparison with the Bayesian Optimization results:
#
#   maxpressure — Max-Pressure phase selection: every DECIDE seconds after the
#                 minimum green, each signal switches to the green phase with the
#                 largest pressure (sum over the movements of that phase of
#                 vehicles on the incoming lane minus vehicles on the outgoing
#                 lane), if it is larger than the pressure of the current phase;
#                 a phase is always ended after the maximum green
#   sotl        — SOTL-request (self-organizing traffic lights): during green the
#                 counter kappa accumulates, every second, the number of vehicles
#                 within SOTL_OMEGA metres of the stop line on the red approaches;
#                 after the minimum green, the signal advances to the next phase in
#                 the cycle when kappa reaches SOTL_THETA (or after the maximum green)
#
# Both controllers act on the green phases of the 10 signals (phase indices
# 0, 2, 4 ...) through TraCI and keep the original intermediate (yellow) phases
# of the network. Green limits are the same as in BO: 20..90 s.
# Simulation settings are those of the BO runs (deterministic, step 1 s, 20 h).
#
# SUMO's built-in "sotl_*" programs are not used: they need phase annotations
# (target/declarative lanes) that the OSM-derived network does not have.
#
# Usage:
#   python run_adaptive_baselines.py both                  # Scenario 1, both controllers
#   python run_adaptive_baselines.py maxpressure --scenario 2

import libsumo as traci

import argparse
import os
import shutil
import xml.etree.ElementTree as ET

from sumo_runner import (
    SIMULATION_TIME_LIMIT,
    TRAFFIC_LIGHTS,
    get_paths,
    parse_tripinfo_file,
    rewrite_net_file,
)

# =========================================================
# CONTROLLER SETTINGS
# =========================================================

MIN_GREEN  = 20     # s, as the lower BO bound
MAX_GREEN  = 90     # s, as the upper BO bound
DECIDE     = 5      # s, Max-Pressure decision interval
SOTL_THETA = 50.0   # veh*s, SOTL switching threshold
SOTL_OMEGA = 80.0   # m, SOTL look-ahead distance from the stop line


# =========================================================
# ORIGINAL DURATIONS (pristine template)
# =========================================================

def read_original_durations(paths: dict) -> list[int]:
    """Original (OSM) durations of the green phases 0,2,4... — same order as in rewrite_net_file."""
    if not os.path.exists(paths["net_template"]):
        shutil.copyfile(paths["net_file"], paths["net_template"])
    root = ET.parse(paths["net_template"]).getroot()
    values = []
    for tls_id, phase_count in TRAFFIC_LIGHTS:
        tl_logic = root.find(f".//tlLogic[@id='{tls_id}']")
        if tl_logic is None:
            raise RuntimeError(f"tlLogic not found: {tls_id}")
        phases = tl_logic.findall("phase")
        for phase_index in range(0, phase_count, 2):
            values.append(int(float(phases[phase_index].get("duration"))))
    return values


# =========================================================
# CONTROLLER
# =========================================================

class AdaptiveSignal:
    """Max-Pressure or SOTL-request control of one signal (green phases = even indices)."""

    def __init__(self, tls_id: str, phase_count: int, kind: str):
        self.tls, self.kind = tls_id, kind
        program = traci.trafficlight.getAllProgramLogics(tls_id)[0]
        self.states = [p.state for p in program.phases]
        self.greens = list(range(0, phase_count, 2))
        # duration of the intermediate phase that follows each green phase
        self.yellow = {g: program.phases[g + 1].duration for g in self.greens}
        # movements (incoming lane, outgoing lane) that have green in each green phase
        links = traci.trafficlight.getControlledLinks(tls_id)
        self.moves = {
            g: sorted({(lk[0][0], lk[0][1]) for i, lk in enumerate(links)
                       if lk and self.states[g][i] in "Gg"})
            for g in self.greens
        }
        self.in_lanes = {g: sorted({m[0] for m in self.moves[g]}) for g in self.greens}

        self.current = 0          # current green phase index
        self.elapsed = 0          # s since the current (green or yellow) phase started
        self.mode    = "green"
        self.target  = None       # next green phase while in yellow
        self.kappa   = 0.0        # SOTL counter

        traci.trafficlight.setPhase(tls_id, 0)
        traci.trafficlight.setPhaseDuration(tls_id, 10000)   # the controller decides when to switch

    def pressure(self, g: int) -> int:
        n = traci.lane.getLastStepVehicleNumber
        return sum(n(a) - n(b) for a, b in self.moves[g])

    def vehicles_near_stop_line(self, lane: str) -> int:
        length = traci.lane.getLength(lane)
        return sum(1 for v in traci.lane.getLastStepVehicleIDs(lane)
                   if traci.vehicle.getLanePosition(v) >= length - SOTL_OMEGA)

    def step(self) -> None:
        self.elapsed += 1

        if self.mode == "yellow":
            if self.elapsed >= self.yellow[self.current]:
                self.current, self.mode, self.elapsed, self.kappa = self.target, "green", 0, 0.0
                traci.trafficlight.setPhase(self.tls, self.current)
                traci.trafficlight.setPhaseDuration(self.tls, 10000)
            return

        target = None

        if self.kind == "sotl":
            served = set(self.in_lanes[self.current])
            red = {ln for g in self.greens if g != self.current for ln in self.in_lanes[g]} - served
            self.kappa += sum(self.vehicles_near_stop_line(ln) for ln in red)
            following = self.greens[(self.greens.index(self.current) + 1) % len(self.greens)]
            if self.elapsed >= MIN_GREEN and (self.kappa >= SOTL_THETA or self.elapsed >= MAX_GREEN):
                target = following

        elif self.elapsed >= MIN_GREEN and self.elapsed % DECIDE == 0:      # Max-Pressure
            p = {g: self.pressure(g) for g in self.greens}
            others = [g for g in self.greens if g != self.current]
            best = max(others, key=lambda g: p[g])
            if p[best] > p[self.current] or self.elapsed >= MAX_GREEN:
                target = best

        if target is not None and target != self.current:
            self.mode, self.target, self.elapsed = "yellow", target, 0
            traci.trafficlight.setPhase(self.tls, self.current + 1)
            traci.trafficlight.setPhaseDuration(self.tls, 10000)


# =========================================================
# TRIPINFO SUMMARY
# =========================================================

def summarize_tripinfo(tripinfo_file: str) -> dict:
    arrived = unfinished = 0
    time_loss = waiting = stops = 0.0
    for _, el in ET.iterparse(tripinfo_file, events=("end",)):
        if el.tag == "tripinfo":
            if float(el.get("arrival", "-1")) < 0:
                unfinished += 1
            else:
                arrived += 1
                time_loss += float(el.get("timeLoss"))
                waiting += float(el.get("waitingTime"))
                stops += float(el.get("waitingCount"))
            el.clear()
    n = max(arrived, 1)
    return {"arrived": arrived, "unfinished": unfinished,
            "delay_s": time_loss / n, "waiting_s": waiting / n, "stops": stops / n}


# =========================================================
# RUN
# =========================================================

def run_adaptive(kind: str, scenario: int) -> dict:
    paths = get_paths(os.path.join("scenarios", f"scenario{scenario}"))

    # the network keeps its original fixed plan; the controllers override the phase timing
    rewrite_net_file(read_original_durations(paths), paths)

    print(f"\n{'=' * 60}")
    print(f"ADAPTIVE BASELINE — {kind}, scenario {scenario}")
    print(f"min green {MIN_GREEN} s, max green {MAX_GREEN} s"
          + (f", decision every {DECIDE} s" if kind == "maxpressure"
             else f", theta {SOTL_THETA} veh*s, omega {SOTL_OMEGA} m"))
    print(f"{'=' * 60}")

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

    print("\nSTART SUMO")
    traci.start(sumo_cmd)
    try:
        controllers = [AdaptiveSignal(tls_id, pc, kind) for tls_id, pc in TRAFFIC_LIGHTS]
        while (
            traci.simulation.getTime() < SIMULATION_TIME_LIMIT
            and traci.simulation.getMinExpectedNumber() > 0
        ):
            if traci.simulation.getTime() % 10000 == 0:
                print(traci.simulation.getTime())
            for c in controllers:
                c.step()
            traci.simulationStep()
    finally:
        traci.close()

    result = {"co2_mg": parse_tripinfo_file(paths["tripinfo"])}
    result.update(summarize_tripinfo(paths["tripinfo"]))
    print(f"\nRESULT [{kind}] TOTAL CO2: {result['co2_mg']:.2f}")
    return result


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=["maxpressure", "sotl", "both"],
        help="maxpressure = Max-Pressure; sotl = SOTL-request; both = run sequentially",
    )
    parser.add_argument("--scenario", type=int, default=1, choices=[1, 2, 3])
    args = parser.parse_args()

    kinds = ["maxpressure", "sotl"] if args.mode == "both" else [args.mode]
    results = {k: run_adaptive(k, args.scenario) for k in kinds}

    print(f"\n{'=' * 60}")
    print(f"SUMMARY (scenario {args.scenario})")
    print(f"{'=' * 60}")
    print(f"{'':>12} {'CO2, mg':>18} {'delay, s':>9} {'waiting, s':>11} {'stops':>6} {'arrived':>8} {'unfinished':>11}")
    for k, r in results.items():
        print(f"{k:>12} {r['co2_mg']:>18.2f} {r['delay_s']:>9.1f} {r['waiting_s']:>11.1f} "
              f"{r['stops']:>6.2f} {r['arrived']:>8} {r['unfinished']:>11}")

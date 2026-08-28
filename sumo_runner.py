# sumo_runner.py

import libsumo as traci

import math
import os
import shutil
import xml.etree.ElementTree as ET


print("SUMO_RUNNER FILE:", __file__)
print("TRACI MODULE:", traci.__name__)

if traci.__name__ != "libsumo":
    raise RuntimeError(f"Expected libsumo, got {traci.__name__}")


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =========================================================
# SIMULATION SETTINGS
# =========================================================

# 20 hours
SIMULATION_TIME_LIMIT = 72000

# =========================================================
# TRAFFIC LIGHTS
# =========================================================

TRAFFIC_LIGHTS = [
    ("367834710", 4),
    ("435727413", 4),
    ("313334802", 4),
    ("cluster_9814553094_9852473311_9852473312", 4),
    ("435717983", 6),
    ("435717987", 4),
    ("3385881497", 4),
    ("3770135561", 4),
    ("313334769", 4),
    ("2906105650", 4),
]


# =========================================================
# HELPERS
# =========================================================

def expected_param_count() -> int:
    return sum(
        phase_count // 2
        for _, phase_count in TRAFFIC_LIGHTS
    )


def get_paths(sumo_dir: str) -> dict:
    """
    Returns all paths for the given working folder.
    """
    d = os.path.join(BASE_DIR, sumo_dir)
    return {
        "sumo_dir":     d,
        "sumo_config":  os.path.join(d, "osm.khm.sumocfg"),
        "net_template": os.path.join(d, "osm.khm.template.net.xml"),
        "net_file":     os.path.join(d, "osm.khm.net.xml"),
        "tripinfo":     os.path.join(d, "osm.khm.output.tripinfo.xml"),
    }


# =========================================================
# CURRENT PHASES TABLE
# =========================================================

def print_current_phases(values: list[int], stage_name: str = "") -> None:
    """
    Prints a table of the current phases for every traffic light.
    """
    col_w = 12
    sep   = "-" * (42 + 10 + col_w)

    title = f"Current phases: [{stage_name}]" if stage_name else "Current phases:"
    print(f"\n  {title}")
    print(f"  {'TLS ID':<42} {'phase':>8} {'duration':>{col_w}}")
    print(f"  {sep}")

    value_index = 0

    for tls_id, phase_count in TRAFFIC_LIGHTS:
        first_row = True

        for phase_index in range(0, phase_count, 2):
            tls_label = tls_id if first_row else ""
            first_row = False
            duration  = values[value_index]
            print(
                f"  {tls_label:<42} "
                f"phase[{phase_index}]{'':<2} "
                f"{duration:>{col_w}}s"
            )
            value_index += 1

        print(f"  {sep}")


# =========================================================
# NETWORK REWRITE
# =========================================================

def rewrite_net_file(
    values: list[int],
    paths: dict,
) -> None:
    """
    Only changes phases 1,3,5... (indices 0,2,4...).
    """

    expected = expected_param_count()

    if len(values) != expected:
        raise ValueError(
            f"Expected {expected} values, got {len(values)}"
        )

    net_file     = paths["net_file"]
    net_template = paths["net_template"]

    # create the template only once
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

        if len(phases) < phase_count:
            raise RuntimeError(
                f"{tls_id}: found {len(phases)} phases, "
                f"expected {phase_count}"
            )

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
# PARSE TRIPINFO
# =========================================================

def parse_tripinfo_file(tripinfo_file: str) -> float:
    """
    Sums up CO2_abs from the tripinfo output.
    """

    if not os.path.exists(tripinfo_file):
        raise RuntimeError(
            f"Tripinfo file not found: {tripinfo_file}"
        )

    total_co2 = 0.0
    found = 0

    context = ET.iterparse(tripinfo_file, events=("end",))

    for _, elem in context:

        if elem.tag == "emissions":

            co2 = (
                elem.attrib.get("CO2_abs")
                or elem.attrib.get("CO2")
            )

            if co2 is not None:
                total_co2 += float(co2)
                found += 1

            elem.clear()

    if found == 0:
        raise RuntimeError("No CO2 data found in tripinfo file")

    if not math.isfinite(total_co2):
        raise RuntimeError("Invalid CO2 value")

    return total_co2


# =========================================================
# RUN SIMULATION
# =========================================================

def run_simulation(
    values: list[int],
    sumo_dir: str = "sumo",
) -> float:

    paths = get_paths(sumo_dir)

    print(f"Working dir: {paths['sumo_dir']}")

    # update the traffic lights
    rewrite_net_file(values, paths)

    # remove the old output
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

    print("TOTAL CO2:", total_co2)

    return total_co2

# merge_runs.py
import json
import os

# =========================================================
# FILES FROM BOTH MACHINES
# runs_machine2.jsonl — copy over manually from the second machine
# =========================================================

FILES = [
    "runs_sumo_random4_42.jsonl",    # results from machine 1
    "runs_sumo_random4_137.jsonl",   # results from machine 2
]

OUTPUT = "runs_sumo_random4_256.jsonl"

# =========================================================
# MERGE
# =========================================================

merged = {}  # key -> row with the best score

for filepath in FILES:
    if not os.path.exists(filepath):
        print(f"SKIP (not found): {filepath}")
        continue

    count = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                key = ",".join(map(str, row["values"]))

                # if the combination already exists — keep the better result
                if key not in merged or row["score"] < merged[key]["score"]:
                    merged[key] = row

                count += 1
            except Exception:
                pass

    print(f"Loaded {count} runs from {filepath}")

# =========================================================
# SAVE
# =========================================================

with open(OUTPUT, "w", encoding="utf-8") as f:
    for row in merged.values():
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

best = min(merged.values(), key=lambda r: r["score"])

print(f"\nMerged: {len(merged)} unique runs")
print(f"Saved to: {OUTPUT}")
print(f"\nBest CO2:    {best['score']:.2f}")
print(f"Best values: {best['values']}")

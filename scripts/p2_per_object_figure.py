"""Figure 10: per-object goals and drop rate of the P2 runs at the same 147.5M-sample budget.

Reads the official CPU evaluation JSON files (five evaluation seeds per run) and writes
  evaluations/report_sources/p2_per_object_147M.json  (per-run summary with source SHA-256)
  figures/fig3_p2_per_object.png
Usage: python scripts/p2_per_object_figure.py evaluations/research_20261110
The 30 evaluation files are in that directory; each is an output of `hw2 eval multi/yaw_absolute ... --seed S`.
"""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(sys.argv[1])
SEEDS = [0, 100, 200, 300, 400]
OBJECTS = ["ball", "cube", "cylinder"]
RUNS = [  # label, file prefix, colour
    ("Packaged PPO, seed 1", "p2g_baseline_samebudget", "#c9c8c3"),
    ("Packaged PPO, seed 2", "p2g_baseline_samebudget_s2", "#8a8986"),
    ("v4, seed 1", "p2g_v4_balanced_s1", "#9cc3ee"),
    ("v4, seed 2", "p2g_v4_balanced_s2", "#5d9be0"),
    ("v5 (submitted), seed 1", "p2g_v4_balanced_gamma995_s1", "#1baf7a"),
    ("v5, seed 2", "p2g_v4_balanced_gamma995_s2", "#0f7a54"),
]

summary = {"evaluation": "official CPU evaluator, 64 episodes per object and evaluation seed",
           "evaluation_seeds": SEEDS, "samples_per_run": 147505152, "runs": {}}
for label, prefix, _ in RUNS:
    goals = {o: [] for o in OBJECTS}
    drops = {o: [] for o in OBJECTS}
    worst, sources = [], []
    for s in SEEDS:
        path = RESULTS / f"{prefix}_seed{s}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        sources.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        per = {}
        for part in data["parts"]:
            obj = part["cell"].rsplit("/", 1)[-1]
            per[obj] = part["metrics"]["summary"]
            goals[obj].append(per[obj]["goals_per_episode"])
            drops[obj].append(per[obj]["drop_rate"])
        worst.append(min(per[o]["goals_per_episode"] for o in OBJECTS))
    summary["runs"][label] = {
        "checkpoint": data["checkpoint"], "sources": sources,
        "goals_mean": {o: round(float(np.mean(goals[o])), 3) for o in OBJECTS},
        "drop_rate_mean": {o: round(float(np.mean(drops[o])), 3) for o in OBJECTS},
        "worst_object_per_seed": worst,
        "worst_object_mean": round(float(np.mean(worst)), 3),
        "worst_object_minimum": min(worst),
    }

out_json = REPO / "evaluations" / "report_sources" / "p2_per_object_147M.json"
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0",
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 160})
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
x = np.arange(len(OBJECTS))
width = 0.13
for i, (label, _, colour) in enumerate(RUNS):
    run = summary["runs"][label]
    offset = (i - (len(RUNS) - 1) / 2) * width
    axes[0].bar(x + offset, [run["goals_mean"][o] for o in OBJECTS], width * 0.92, color=colour, label=label)
    axes[1].bar(x + offset, [100 * run["drop_rate_mean"][o] for o in OBJECTS], width * 0.92, color=colour)
for ax, ylabel in zip(axes, ["Goals per episode (mean of 5 seeds)", "Drop rate (%)"]):
    ax.set_xticks(x)
    ax.set_xticklabels(OBJECTS)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
axes[0].legend(fontsize=7.5, ncol=2, loc="upper right")
axes[0].set_ylim(0, 31)
fig.tight_layout()
fig.savefig(REPO / "figures" / "fig3_p2_per_object.png", facecolor="white", bbox_inches="tight")
print(json.dumps({k: (v["worst_object_mean"], v["worst_object_minimum"]) for k, v in summary["runs"].items()}))

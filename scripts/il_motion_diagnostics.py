"""Plot H2 discriminator and reward diagnostics from the workbench logs."""

import argparse
import json
import math
from pathlib import Path
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ITERATION = re.compile(r"Learning iteration\s+(\d+)\s*/\s*(\d+)")
METRIC = re.compile(r"Mean (motion_loss|motion_bonus|motion_pairs) loss:\s*([-+\d.eE]+)")


def read_motion_log(path):
    records = {}
    current = None
    total = None
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = ANSI.sub("", line)
        match = ITERATION.search(line)
        if match:
            current, total = map(int, match.groups())
            records.setdefault(current, {})
        elif current is not None and (match := METRIC.search(line)):
            name, value = match.groups()
            records[current][name] = float(value)
    rows = [{"iteration": i, **values} for i, values in sorted(records.items())
            if {"motion_loss", "motion_bonus", "motion_pairs"} <= values.keys()]
    complete = total is not None and [r["iteration"] for r in rows] == list(range(total))
    tail = [row for row in rows if row["iteration"] > 50]
    loss = statistics.mean(r["motion_loss"] for r in tail) if tail else None
    bonus = statistics.mean(r["motion_bonus"] for r in tail) if tail else None
    has_pairs = bool(tail) and all(r["motion_pairs"] > 0 for r in tail)
    return {"rows": rows, "complete": complete, "mean_loss_after_iteration_50": loss,
            "mean_bonus_after_iteration_50": bonus,
            "below_registered_loss_gate": loss < .05 if complete and has_pairs else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", default=["p1g_il_h2_s1", "p1g_il_h2_s2"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)
    results = {}
    for name in args.runs:
        path = args.jobs / name / "output.log"
        results[name] = read_motion_log(path) if path.exists() else {"rows": [], "complete": False}
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5.6), layout="constrained")
    for name, result in results.items():
        rows = result["rows"]
        if rows:
            suffix = "" if result["complete"] else " (partial)"
            for axis, metric in zip(axes, ("motion_loss", "motion_bonus"), strict=True):
                axis.plot([r["iteration"] for r in rows], [r[metric] for r in rows],
                          label=name + suffix)
    axes[0].axhline(math.log(2), ls="--", color="#6b7280", label="random classifier (ln 2)")
    axes[0].axhline(.05, ls=":", color="#c2410c", label="registered loss threshold (0.05)")
    axes[0].set_ylabel("Discriminator logistic loss")
    axes[1].set_ylabel("Mean added motion reward")
    axes[1].set_xlabel("PPO iteration")
    for axis in axes:
        axis.axvline(50, lw=.8, color="#94a3b8")
        axis.grid(alpha=.2)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    report = {"runs": results, "note": "Loss and measured bonus are separate quantities; low loss alone does not measure reward magnitude."}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {k: v for k, v in result.items() if k != "rows"} for name, result in results.items()}))


if __name__ == "__main__":
    main()

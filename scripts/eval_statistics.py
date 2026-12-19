"""Summarize official evaluation episodes; never replace the official score.

Run through tools/hw2.ps1 module scripts.eval_statistics RESULT --output FILE.
Optional --baseline RESULT reports independent-bootstrap differences. Same
seed is not enough to establish paired episodes after policy-dependent resets.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def interval(values):
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def groups(result):
    if result.get("error"):
        raise ValueError(f"Evaluation failed: {result['error']}")
    output = {}
    # Multi's parent metrics repeat its worst child; do not count it twice.
    if result.get("parts"):
        for part in result["parts"]:
            output.update(groups(part))
    else:
        metrics = result.get("metrics") or {}
        episodes = metrics.get("episodes", [])
        if len(episodes) < 2:
            raise ValueError(f"Need >=2 episodes: {result.get('cell')}")
        output[result["cell"]] = metrics
    for challenge in result.get("challenges", []):
        output.update(groups(challenge))
    return output


def summarize(result, repeats=10000, seed=20261110):
    rng = np.random.default_rng(seed)
    rows, samples = {}, {}
    for cell, metrics in groups(result).items():
        episodes = metrics["episodes"]
        goals = np.asarray([ep["goals_reached"] for ep in episodes], dtype=float)
        if not np.isfinite(goals).all() or (goals < 0).any():
            raise ValueError(f"Invalid goal values: {cell}")
        count = len(goals)
        expected = metrics["summary"]["goals_per_episode"]
        if not np.isclose(goals.mean(), expected):
            raise ValueError(f"Episode data contradicts official mean: {cell}")
        # Bound temporary memory even for future larger evaluation sets.
        means = np.concatenate([
            goals[rng.integers(count, size=(min(256, repeats - offset), count))].mean(axis=1)
            for offset in range(0, repeats, 256)
        ])
        rows[cell] = {
            "episodes": count,
            "mean_goals": float(goals.mean()),
            "mean_goals_95ci": interval(means),
            "drop_rate": sum(bool(ep["dropped"]) for ep in episodes) / count,
            "protocol": {key: metrics["summary"][key]
                         for key in ("max_steps", "success_tolerance_rad")},
        }
        samples[cell] = means
    if result.get("parts"):
        labels = [part["cell"] for part in result["parts"]]
        worst_bootstrap = np.stack([samples[key] for key in labels]).min(axis=0)
        rows["__worst_object__"] = {
            "mean_goals": min(rows[key]["mean_goals"] for key in labels),
            "mean_goals_95ci": interval(worst_bootstrap),
            "observed_worst_object": min(labels, key=lambda key: rows[key]["mean_goals"]),
            "protocol": {key: rows[key]["protocol"] for key in labels},
            "caution": "Exploratory minimum-of-means percentile interval; non-smooth at tied means.",
        }
        samples["__worst_object__"] = worst_bootstrap
    return rows, samples


def compare(candidate, baseline, repeats=10000, seed=20261110):
    if candidate["cell"] != baseline["cell"]:
        raise ValueError("Different cells cannot be compared")
    rows, draws = summarize(candidate, repeats, seed)
    base_rows, base_draws = summarize(baseline, repeats, seed + 1)
    if rows.keys() != base_rows.keys():
        raise ValueError("Objects/challenge scenarios differ")
    differences = {}
    for cell in rows:
        if rows[cell]["protocol"] != base_rows[cell]["protocol"]:
            raise ValueError(f"Evaluation duration/tolerance differ: {cell}")
        ci = interval(draws[cell] - base_draws[cell])
        differences[cell] = {
            "candidate_minus_baseline": rows[cell]["mean_goals"] - base_rows[cell]["mean_goals"],
            "difference_95ci": ci,
            "exploratory_direction": "positive" if ci[0] > 0 else "negative" if ci[1] < 0 else "uncertain",
        }
    return rows, base_rows, differences


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result")
    parser.add_argument("--baseline")
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261110)
    args = parser.parse_args()
    if not 1000 <= args.repeats <= 100000:
        parser.error("--repeats must be between 1000 and 100000")
    result, provenance = read(args.result)
    out = {
        "source": provenance,
        "method": "independent episode percentile bootstrap, exploratory nominal 95% intervals",
        "repeats": args.repeats, "bootstrap_seed": args.seed,
        "limits": [
            "Assumes independent evaluation episodes; simulator/batch correlations are not modeled.",
            "No training-seed uncertainty or multiple-checkpoint/multiple-comparison correction.",
            "Same evaluator seed does not prove paired trajectories; no paired test is performed.",
            "Verify sample budgets, environment backend, seed and config provenance separately.",
            "A positive interval is exploratory evidence, not a guaranteed improvement or official score.",
        ],
    }
    if args.baseline:
        baseline, out["baseline_source"] = read(args.baseline)
        out["groups"], out["baseline_groups"], out["differences"] = compare(
            result, baseline, args.repeats, args.seed)
    else:
        out["groups"], _ = summarize(result, args.repeats, args.seed)
    path = Path(args.output)
    if path.exists():
        raise FileExistsError(f"Preserve earlier analysis; choose a new output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

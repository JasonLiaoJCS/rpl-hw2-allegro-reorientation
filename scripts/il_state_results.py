"""Summarize matched official IL evaluations by training seed."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
from scipy.stats import t


EVAL_SEEDS = (0, 100, 200, 300, 400)
RECORD = re.compile(r"(p1g_il_(.+)_s([1-5]))_eval_seed(0|100|200|300|400)\.json")


def read_goal(path, run):
    result = json.loads(path.read_bytes())
    if (result.get("error") or result["cell"] != "so3_absolute/ball"
            or result["checkpoint"] != f"runs/research/{run}/model_374.pt"):
        raise ValueError(f"Wrong cell, checkpoint or unsuccessful result: {path}")
    metrics = result["metrics"]
    rows = metrics["episodes"]
    keys = {(r["round_index"], r["env_index"]) for r in rows}
    if len(rows) != 64 or keys != {(i, j) for i in range(4) for j in range(16)}:
        raise ValueError(f"Expected four complete 16-environment rounds: {path}")
    goals = np.asarray([r["goals_reached"] for r in rows], dtype=float)
    mean = goals.mean()
    if not np.isfinite(goals).all() or not np.isclose(mean, metrics["summary"]["goals_per_episode"]):
        raise ValueError(f"Episode goals disagree with official summary: {path}")
    return float(mean)


def infer_difference(candidate, baseline, *, repeats=10000, seed=20261113):
    candidate, baseline = np.asarray(candidate, float), np.asarray(baseline, float)
    if candidate.shape != (5,) or baseline.shape != (5,):
        raise ValueError("The preregistered test needs five training seeds per arm")
    rng = np.random.default_rng(seed)
    difference = float(candidate.mean() - baseline.mean())
    draws = rng.choice(candidate, (repeats, 5)).mean(1) - rng.choice(baseline, (repeats, 5)).mean(1)
    bootstrap = np.quantile(draws, [.025, .975]).tolist()
    vx, vy = candidate.var(ddof=1) / 5, baseline.var(ddof=1) / 5
    if vx + vy > 0:
        df = (vx + vy) ** 2 / (vx ** 2 / 4 + vy ** 2 / 4)
        half = float(t.ppf(.975, df) * np.sqrt(vx + vy))
    else:
        df, half = None, 0.0
    welch = [difference - half, difference + half]
    pooled = np.r_[candidate, baseline]
    observed = abs(difference)
    counts = []
    for ix in combinations(range(10), 5):
        in_group = np.zeros(10, dtype=bool)
        in_group[list(ix)] = True
        d = abs(pooled[in_group].mean() - pooled[~in_group].mean())
        counts.append(d >= observed - 1e-12)
    agrees_positive = bootstrap[0] > 0 and welch[0] > 0
    agrees_negative = bootstrap[1] < 0 and welch[1] < 0
    return {
        "difference": difference, "bootstrap_95ci": bootstrap, "welch_95ci": welch,
        "welch_df": float(df) if df is not None else None,
        "exact_permutation_two_sided_p": sum(counts) / len(counts), "permutations": len(counts),
        "decision": "higher" if agrees_positive else "lower" if agrees_negative else "inconclusive",
    }


def summarize(directory):
    records = {}
    for path in sorted(directory.glob("p1g_il_*_eval_seed*.json")):
        match = RECORD.fullmatch(path.name)
        if match:
            run, arm, seed, base = match.groups()
            records.setdefault(arm, {}).setdefault(int(seed), {})[int(base)] = read_goal(path, run)
    if "ppo" not in records:
        raise ValueError("No official PPO evaluation rows")
    arms, means = {}, {}
    for arm, seeds in records.items():
        arms[arm], means[arm] = {}, {}
        for seed, by_eval in sorted(seeds.items()):
            missing = [value for value in EVAL_SEEDS if value not in by_eval]
            mean = float(np.mean(list(by_eval.values()))) if not missing else None
            arms[arm][str(seed)] = {"eval_goals": by_eval, "missing_eval_seeds": missing, "mean": mean}
            if mean is not None:
                means[arm][seed] = mean
    comparisons = {}
    for arm in sorted(set(arms) - {"ppo"}):
        method, base = means[arm], means["ppo"]
        comparison = {
            "complete_training_seeds": sorted(method),
            "original_two_beat_both": min(method[1], method[2]) > max(base[1], base[2])
            if {1, 2} <= method.keys() and {1, 2} <= base.keys() else None,
            "main_analysis": None,
        }
        if len(method) == len(base) == 5:
            comparison["main_analysis"] = infer_difference(list(method.values()), list(base.values()))
        comparisons[arm] = comparison
    return {
        "arms": arms, "comparisons": comparisons,
        "unit": "training seed, averaged over five fixed official evaluation seeds",
        "original_rule": "Descriptive only; under exchangeable continuous scores, either specified pair wins both with probability 1/6.",
        "permutation_assumption": "Exchangeability of training-seed means across arms under the null.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.results)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({arm: {seed: row["mean"] for seed, row in rows.items()}
                      for arm, rows in report["arms"].items()}))


if __name__ == "__main__":
    main()

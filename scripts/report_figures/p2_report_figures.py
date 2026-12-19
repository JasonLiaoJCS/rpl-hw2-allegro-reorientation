"""Section 3 (P2) report figures that summarise every 147.5M-sample run, the acceptance tests on reserved
seeds, the object weights during training, training curves and when drops happen.

Reads only files tracked in this repository:
  evaluations/research_20261110/            official CPU evaluation JSONs (seeds 0-400) and provenance files
  evaluations/report_sources_20261114/p2_lower_entropy/
  evaluations/report_sources_20261115/p2/   arm A, 2048-env seed-2 (yaw and SO(3)) evaluations, exported training curves
Writes figures/p2/*.png and evaluations/report_sources_20261115/p2/p2_all_arms_147M.json.
Usage (any Python with matplotlib):  python scripts/report_figures/p2_report_figures.py
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
EV = REPO / "evaluations"
R10, S14, S15 = EV / "research_20261110", EV / "report_sources_20261114/p2_lower_entropy", EV / "report_sources_20261115/p2"
OUT = REPO / "figures/p2"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 100, 200, 300, 400]
OBJECTS = ["ball", "cube", "cylinder"]

GRAY, LIGHTGRAY, BLUE, LIGHTBLUE = "#8a8986", "#c9c8c3", "#2a78d6", "#9cc3ee"
GREEN, ORANGE, YELLOW = "#1baf7a", "#eb6834", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
OBJ_COLOUR = {"ball": YELLOW, "cube": BLUE, "cylinder": ORANGE}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160, "legend.frameon": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("result", data)


def run_summary(directory, prefix):
    """Worst object per evaluation seed (as the grader scores it) plus per-object episodes."""
    worst, files, episodes = [], [], {o: [] for o in OBJECTS}
    for s in SEEDS:
        path = directory / f"{prefix}_seed{s}.json"
        data = load(path)
        per = {p["cell"].rsplit("/", 1)[-1]: p["metrics"] for p in data["parts"]}
        worst.append(min(per[o]["summary"]["goals_per_episode"] for o in OBJECTS))
        assert abs(worst[-1] - data["score"]["value"]) < 1e-9, path
        for o in OBJECTS:
            episodes[o].extend(per[o]["episodes"])
        files.append({"file": path.relative_to(REPO).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return {"worst_per_eval_seed": worst, "mean": float(np.mean(worst)), "lowest": min(worst),
            "sources": files, "_episodes": episodes}


# ---------------------------------------------------------------- 1. every 147.5M-sample run
ARMS = [  # label, colour, [(training seed, directory, file prefix)]
    ("Packaged PPO, 1024 envs", GRAY, [(1, R10, "p2g_baseline_samebudget"), (2, R10, "p2g_baseline_samebudget_s2")]),
    ("Packaged recipe, 2048 envs", LIGHTGRAY, [(1, R10, "p2g_r1"), (2, S15, "p2g_yaw_2048_samebudget_s2")]),
    ("A: + object-aware critic", LIGHTBLUE, [(1, S15, "p2g_v4_asym_s1"), (2, S15, "p2g_v4_asym_s2")]),
    ("C = v4: A + object-weighted updates", BLUE,
     [(s, R10, f"p2g_v4_balanced_s{s}") for s in (1, 2, 3, 4)]),
    ("C with entropy 0.001", ORANGE,
     [(1, S14, "p2g_v4_balanced_ent001_s1_r439"), (2, S14, "p2g_v4_balanced_ent001_s2")]),
    ("v5: C with γ = 0.995", GREEN,
     [(s, R10, f"p2g_v4_balanced_gamma995_s{s}") for s in (1, 2, 3, 4)]),
]
summary, runs = {"note": "Worst-object goals per episode, official CPU evaluator, evaluation seeds 0-400, "
                         "64 episodes per object and seed. 147,505,152 samples per run "
                         "(C with entropy 0.001, seed 1: 147,554,304 after one resume).", "arms": {}}, {}
for label, _, members in ARMS:
    summary["arms"][label] = {}
    for seed, directory, prefix in members:
        r = run_summary(directory, prefix)
        runs[(label, seed)] = r
        summary["arms"][label][f"training seed {seed}"] = {k: v for k, v in r.items() if not k.startswith("_")}
(S15 / "p2_all_arms_147M.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

fig, ax = plt.subplots(figsize=(7.6, 3.6))
for row, (label, colour, members) in enumerate(ARMS):
    y = len(ARMS) - 1 - row
    means = [runs[(label, s)]["mean"] for s, _, _ in members]
    for (seed, _, _), m in zip(members, means):
        low = runs[(label, seed)]["lowest"]
        ax.plot([low, m], [y, y], color=colour, linewidth=1.2, alpha=0.6, zorder=2)
        ring = label.startswith("v5") and seed == 1
        ax.scatter([m], [y], s=70 if ring else 46, color=colour, edgecolor=INK if ring else "white",
                   linewidth=1.6 if ring else 1.0, zorder=4)
    ax.plot([np.mean(means)] * 2, [y - 0.32, y + 0.32], color=INK, linewidth=1.6, zorder=3)
    ax.text(16.15, y, f"{np.mean(means):.2f}", va="center", fontsize=8.5, color=INK2)
ax.set_yticks(range(len(ARMS)))
ax.set_yticklabels([a[0] for a in ARMS][::-1], fontsize=8.5)
ax.set_xlim(7.5, 16.9)
ax.set_xlabel("worst-object goals per episode")
ax.grid(axis="y", visible=False)
ax.text(16.15, len(ARMS) - 0.45, "arm\nmean", fontsize=7.5, color=INK2, va="bottom")
save(fig, "p2_all_arms_147M.png")

# ---------------------------------------------------------------- 2. reserved-seed acceptance tests
v4p = json.loads((R10 / "p2_v4_421_provenance.json").read_text(encoding="utf-8"))
v5p = json.loads((R10 / "p2_v5_485_provenance.json").read_text(encoding="utf-8"))["reserved_official_cpu"]
panels = [
    ("(a) v3 → v4, seeds 1500–1900", v4p["acceptance_base_seeds"],
     [("v3", GRAY, v4p["incumbent_worst_scores"]), ("v4", BLUE, v4p["candidate_worst_scores"])]),
    ("(b) v4 → v5, seeds 2500–2900", [r["base_seed"] for r in v5p["c1"]["rows"]],
     [("v4", BLUE, [r["worst_goals"] for r in v5p["c1"]["rows"]]),
      ("v5", GREEN, [r["worst_goals"] for r in v5p["gamma995"]["rows"]])]),
]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
for ax, (title, seeds, series) in zip(axes, panels):
    x = np.arange(len(seeds))
    for i in x:
        ax.plot([i, i], [series[0][2][i], series[1][2][i]], color=LIGHTGRAY, linewidth=1.5, zorder=1)
    for name, colour, vals in series:
        ax.scatter(x, vals, s=46, color=colour, edgecolor="white", linewidth=1, zorder=3)
        ax.axhline(np.mean(vals), color=colour, linewidth=1.2, linestyle=":", zorder=2)
        ax.text(len(seeds) - 0.55, np.mean(vals) + 0.12, f"{name} mean {np.mean(vals):.2f}", fontsize=8,
                color=INK2, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(seeds, fontsize=8.5)
    ax.set_xlim(-0.4, len(seeds) + 1.3)
    ax.set_title(title)
    ax.set_xlabel("reserved evaluation seed")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("worst-object goals")
axes[0].set_ylim(8.5, 16.5)
save(fig, "p2_reserved_seeds.png")

# ---------------------------------------------------------------- 3. curves: object weights, training goals, action std
curves = {}
with (S15 / "p2_training_curves.csv").open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        curves.setdefault(row["run"], []).append(row)


def series(run, key, window=25):
    rows = [r for r in curves[run] if r[key] != ""]
    x = np.array([int(r["cumulative_samples"]) for r in rows]) / 1e6
    y = np.array([float(r[key]) for r in rows])
    k = np.ones(window) / window
    return x[window - 1:], np.convolve(y, k, mode="valid")


fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), sharey=True)
for ax, (run, title) in zip(axes, [("v4_C_s1", "(a) v4 (γ = 0.99), training seed 1"),
                                   ("v5_s1", "(b) v5 (γ = 0.995), training seed 1")]):
    for o in OBJECTS:
        x, y = series(run, f"w_{o}")
        ax.plot(x, y, color=OBJ_COLOUR[o], linewidth=2)
        ax.text(x[-1] + 3, y[-1] + (0.07 if o == "ball" else 0), o, color=INK2, fontsize=8.5, va="center")
    for bound in (0.5, 2.0):
        ax.axhline(bound, color=INK2, linewidth=0.8, linestyle=":")
    ax.set_title(title)
    ax.set_xlabel("training samples (millions)")
    ax.set_xlim(0, 172)
axes[0].set_ylabel("object weight $w_k$ (25-update mean)")
axes[0].set_ylim(0.3, 2.15)
save(fig, "p2_object_weights.png")

CURVE_RUNS = [("packaged_1024_s1", "Packaged PPO, 1024 envs", GRAY),
              ("A_asym_s1", "A: object-aware critic", LIGHTBLUE), ("v4_C_s1", "v4 (C)", BLUE), ("v5_s1", "v5", GREEN)]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1.5, 1]})
for run, label, colour in CURVE_RUNS:
    x, y = series(run, "goals", 50)
    axes[0].plot(x, y, color=colour, linewidth=2 if run in ("v4_C_s1", "v5_s1") else 1.5, label=label)
axes[0].set_title("(a) Training goals, mixed pool, training seed 1")
axes[0].set_xlabel("training samples (millions)")
axes[0].set_ylabel("goals per episode (50-update mean)")
axes[0].legend(fontsize=7.5, loc="lower right")
for run, label, colour in [("v4_C_s1", "entropy 0.01 (v4)", BLUE), ("C_lowentropy_s1", "entropy 0.001", ORANGE)]:
    x, y = series(run, "action_std", 1)
    axes[1].plot(x, y, color=colour, linewidth=2)
    axes[1].text(x[-1] - 2, y[-1] * (0.55 if run == "v4_C_s1" else 1.35), label, color=INK2, fontsize=8,
                 ha="right", va="top" if run == "v4_C_s1" else "bottom")
axes[1].set_yscale("log")
axes[1].set_title("(b) Policy action std, recipe C")
axes[1].set_xlabel("training samples (millions)")
axes[1].set_ylabel("mean Gaussian std (log scale)")
save(fig, "p2_training_curves.png")

# ---------------------------------------------------------------- 4. when drops happen (survival of the grasp)
SURV = [(("Packaged PPO, 1024 envs", 1), "Packaged PPO, seed 1", GRAY),
        (("C = v4: A + object-weighted updates", 1), "v4, seed 1", BLUE),
        (("v5: C with γ = 0.995", 1), "v5 (submitted), seed 1", GREEN)]
fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7), sharey=True)
steps = np.arange(0, 401)
for ax, o in zip(axes, OBJECTS):
    for key, label, colour in SURV:
        eps = runs[key]["_episodes"][o]
        drop_at = np.array([e["length"] for e in eps if e["dropped"]])
        held = np.array([1 - np.mean([e["dropped"] and e["length"] <= t for e in eps]) for t in steps])
        ax.plot(steps, 100 * held, color=colour, linewidth=2, label=label)
        assert len(eps) == 320 and len(drop_at) == sum(e["dropped"] for e in eps)
    ax.set_title(o)
    ax.set_xlabel("control step")
    ax.set_xlim(0, 400)
axes[0].set_ylabel("no drop yet (%)")
axes[0].set_ylim(40, 101)
axes[0].legend(fontsize=7.5, loc="lower left")
save(fig, "p2_drop_timing.png")

drop_stats = {}
for key, label, _ in SURV:
    drop_stats[label] = {}
    for o in OBJECTS:
        eps = runs[key]["_episodes"][o]
        d = [e["length"] for e in eps if e["dropped"]]
        drop_stats[label][o] = {"episodes": len(eps), "drops": len(d),
                                "drops_by_step_10": sum(x <= 10 for x in d), "drops_by_step_100": sum(x <= 100 for x in d),
                                "median_drop_step": float(np.median(d)) if d else None}
(S15 / "p2_drop_timing.json").write_text(json.dumps(drop_stats, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: {s: round(v["mean"], 3) for (a, s), v in runs.items() if a == k} for k, *_ in ARMS}, indent=1))
print(json.dumps(drop_stats, indent=1))

# ---------------------------------------------------------------- 5. full SO(3) goals, per object (Section 7)
SO3 = [("packaged recipe, 2048 envs, seed 1", LIGHTGRAY, R10, "p2g_so3_v3recipe"),
       ("packaged recipe, 2048 envs, seed 2", GRAY, S15, "p2g_so3_v3recipe_s2"),
       ("submitted P2 recipe (v5), seed 1", GREEN, R10 / "p2_so3_v5recipe", "p2g_so3_v5recipe_s1")]
so3 = {}
for label, _, directory, prefix in SO3:
    goals, drops = {o: [] for o in OBJECTS}, {o: [] for o in OBJECTS}
    for s in SEEDS:
        data = load(directory / f"{prefix}_seed{s}.json")
        for p in data["parts"]:
            o = p["cell"].rsplit("/", 1)[-1]
            goals[o].append(p["metrics"]["summary"]["goals_per_episode"])
            drops[o].append(p["metrics"]["summary"]["drop_rate"])
    so3[label] = {"goals": {o: float(np.mean(goals[o])) for o in OBJECTS},
                  "drop_rate": {o: float(np.mean(drops[o])) for o in OBJECTS}}
(S15 / "p2_so3_per_object.json").write_text(json.dumps(so3, indent=2) + "\n", encoding="utf-8")
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9))
x = np.arange(3)
w = 0.26
for i, (label, colour, _, _) in enumerate(SO3):
    off = (i - 1) * w
    g = axes[0].bar(x + off, [so3[label]["goals"][o] for o in OBJECTS], w * 0.92, color=colour, label=label)
    d = axes[1].bar(x + off, [100 * so3[label]["drop_rate"][o] for o in OBJECTS], w * 0.92, color=colour)
    for b in g:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{b.get_height():.1f}", ha="center",
                     fontsize=7, color=INK2)
    for b in d:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.0f}", ha="center",
                     fontsize=7, color=INK2)
for ax, title in zip(axes, ["(a) goals per episode, mean of 5 seeds", "(b) drop rate (%)"]):
    ax.set_xticks(x)
    ax.set_xticklabels(OBJECTS)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
axes[0].set_ylim(0, 12.5)
axes[1].set_ylim(0, 38)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
save(fig, "p2_so3_per_object.png")
print(json.dumps(so3, indent=1))

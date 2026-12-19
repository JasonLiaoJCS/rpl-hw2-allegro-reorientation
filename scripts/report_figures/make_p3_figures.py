"""P3 report figures (Section 4). Reads only tracked files under github_repo/evaluations.

Usage (RPL-HW2 WSL env):  python make_p3_figures.py <path to github_repo>
Writes figures/p3/chart_p3_seed_schedules.png and chart_p3_no_adaptation.png
and prints every plotted number so it can be checked against the report text.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(sys.argv[1])
EV = REPO / "evaluations"
OUT = REPO / "figures" / "p3"
OUT.mkdir(parents=True, exist_ok=True)

# Same tokens as records/report_rewrite/make_figures.py
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, LIGHTGRAY = "#8a8986", "#c9c8c3"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160,
    "legend.frameon": False, "axes.titlesize": 11, "axes.titleweight": "bold",
})


def load(rel):
    return json.loads((EV / rel).read_text(encoding="utf-8"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)



# ---------------------------------------------------------- B. three seed schedules
orig = {r["scenario"]: r["policies"] for r in load("research_20261110/p3_v3_stress_comparison_316.json")["scenarios"]}
rep = load("p3_stress_multiseed/replication_summary.json")["by_offset"]
new = {off: {r["scenario"]: r for r in rep[off]["rows"]} for off in ("10000", "20000")}
scen = [s for s in new["10000"]
        if all(new[o][s]["v3_asym305_s1"]["proxy_normalized_point"] is not None for o in new)
        and orig[s]["v3_asym305_s1"].get("normalized") is not None]
diff = {"original": [], "10000": [], "20000": []}
for s in scen:
    diff["original"].append(orig[s]["v3_asym305_s1"]["normalized"] - orig[s]["rma_v2"]["normalized"])
    for o in ("10000", "20000"):
        diff[o].append(new[o][s]["v3_asym305_s1"]["proxy_normalized_point"] - new[o][s]["rma_v2"]["proxy_normalized_point"])
print(f"\nB. {len(scen)} scenarios normalizable under all three schedules")
for k, v in diff.items():
    print(f"  {k:9s} mean v3 - RMA v2 = {np.mean(v):+.3f}")
for i, s in enumerate(scen):
    print(f"  {s:22s}" + "  ".join(f"{diff[k][i]:+.3f}" for k in diff))

labels = scen + ["mean of the 13"]
fig, ax = plt.subplots(figsize=(7.4, 5.2))
ys = np.arange(len(labels))[::-1]
styles = [("original", "original seed schedule", BLUE, "o"), ("10000", "seed + 10,000", ORANGE, "s"),
          ("20000", "seed + 20,000", AQUA, "^")]
for j, (k, name, c, m) in enumerate(styles):
    vals = diff[k] + [np.mean(diff[k])]
    off = (j - 1) * 0.22
    ax.scatter(vals, ys + off, s=36, color=c, marker=m, label=name, zorder=3, edgecolor="white", linewidth=0.8)
ax.axvline(0, color=INK2, linewidth=1.1)
ax.axhline(0.5, color=LIGHTGRAY, linewidth=1.0)
ax.set_yticks(ys)
ax.set_yticklabels(labels, fontsize=8.3)
ax.set_xlim(-0.75, 0.75)
ax.text(-0.72, len(labels) - 0.35, "← RMA v2 better", fontsize=8, color=INK2)
ax.text(0.72, len(labels) - 0.35, "v3 better →", fontsize=8, color=INK2, ha="right")
ax.set_ylim(-0.7, len(labels) + 0.1)
ax.set_xlabel("normalised score, v3 minus RMA v2 (64 episodes per policy and scenario)")
ax.grid(axis="y", visible=False)
ax.legend(fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.45, 1.0))
save(fig, "chart_p3_seed_schedules.png")

# ------------------------------------------------------------- C. no adaptation
na = load("report_sources/p3_no_adaptation_4seeds.json")
pub = na["public_scenarios"]
seeds = [str(s) for s in na["training_seeds"]]


def eight(run, key):
    return np.mean([run["scenarios"][s][key] for s in pub])


g = {arm: [eight(na["runs"][arm][s], "goals") for s in seeds] for arm in ("current", "history")}
d = {arm: [100 * eight(na["runs"][arm][s], "drop_rate") for s in seeds] for arm in ("current", "history")}
print("\nC. 8-scenario mean per training seed (eval seeds 0/100/200)")
for i, s in enumerate(seeds):
    print(f"  seed {s}: current {g['current'][i]:.2f} / {d['current'][i]:.1f}%   history {g['history'][i]:.2f} / {d['history'][i]:.1f}%")
pg, pd = na["paired_history_minus_current"]["goals"], na["paired_history_minus_current"]["drop_rate"]
print("  paired goals", pg["mean"], pg["ci95"], " paired drop", pd["mean"], pd["ci95"])

fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9), sharey=True)
yy = np.arange(len(seeds))[::-1]
for ax, data, title, unit, paired, scale in [
    (axes[0], g, "(a) Goals per episode, 8 public scenarios", "goals", pg, 1),
    (axes[1], d, "(b) Drop rate, 8 public scenarios (%)", "points", pd, 100),
]:
    for i in range(len(seeds)):
        ax.plot([data["current"][i], data["history"][i]], [yy[i] + 0.09, yy[i] - 0.09], color=LIGHTGRAY, linewidth=2, zorder=1)
    ax.scatter(data["current"], yy + 0.09, s=55, color=ORANGE, marker="s", zorder=3, edgecolor="white", linewidth=1,
               label="current frame only")
    ax.scatter(data["history"], yy - 0.09, s=60, color=BLUE, marker="o", zorder=4, edgecolor="white", linewidth=1,
               label="10-frame history (submitted recipe)")
    ax.set_yticks(yy)
    ax.set_yticklabels([f"training seed {s}" for s in seeds], fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=9.5)
    lo, hi = paired["ci95"]
    ax.set_xlabel(f"paired mean {scale * paired['mean']:+.2f} {unit}, 95% CI [{scale * lo:+.2f}, {scale * hi:+.2f}]",
                  fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(seeds) - 0.4)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.98))
axes[1].tick_params(axis="y", length=0)
save(fig, "chart_p3_no_adaptation.png")

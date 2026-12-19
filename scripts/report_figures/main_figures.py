"""Build report Figures 1, 2 and 4-8 (figures/fig*.png) from the evaluation evidence in this repository.

Usage: python scripts/report_figures/main_figures.py OUT_DIR. Figure 3 (fig3_p2_per_object.png) comes from
scripts/p2_per_object_figure.py; the fig3 drawn here is an older P2 version and is not used in the report.

Every value below is copied from the cited evidence file in github_repo/evaluations.
Run inside the RPL-HW2 WSL env:  python make_figures.py <output_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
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


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def bar_labels(ax, bars, fmt="{:.1f}", dy=0.2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=8, color=INK2)


# 1. Final acceptance of the submission manifest.
eval_dir = Path(__file__).resolve().parents[2] / "evaluations"
acceptance = json.loads((eval_dir / "final_acceptance_20261112/summary.json").read_text(encoding="utf-8"))
p2 = json.loads((eval_dir / "research_20261110/p2_v5_485_provenance.json").read_text(encoding="utf-8"))
cells = ["P1 ball", "P1 cube", "P1 cylinder", "P2 v5 (worst object)", "P3 (graded)"]
source = acceptance["cells"]
keys = ["p1_ball", "p1_cube", "p1_cylinder", "p2", "p3"]
tier3 = [source[key]["tier3_floor"] for key in keys]
runs = [[row["score"] for row in source[key]["runs"]] for key in keys]
runs[3] = [r["worst_goals"] for r in p2["reserved_official_cpu"]["gamma995"]["rows"]]
seed_sets = [acceptance["base_seeds"]] * len(cells)
seed_sets[3] = [r["base_seed"] for r in p2["reserved_official_cpu"]["gamma995"]["rows"]]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
for i, (r, t, seeds) in enumerate(zip(runs, tier3, seed_sets, strict=True)):
    ratio = np.array(r) / t
    y = len(cells) - 1 - i
    color = AQUA if i == 3 else BLUE
    ax.scatter(ratio, np.full(len(seeds), y), s=36, color=color, alpha=0.65, zorder=3, edgecolor="white", linewidth=1)
    ax.scatter([ratio.mean()], [y], s=90, marker="D", color=color, zorder=4, edgecolor="white", linewidth=1.5)
    ax.text(ratio.max() + 0.12, y, f"{np.mean(r):.2f} goals · seeds {seeds[0]}–{seeds[-1]}",
            va="center", fontsize=8.5, color=INK2)
ax.axvline(1.0, color=ORANGE, linewidth=2)
ax.text(1.05, len(cells) - 0.45, "full-score threshold", color=INK2, fontsize=8.5)
ax.set_yticks(range(len(cells)))
ax.set_yticklabels(cells[::-1])
ax.set_xlim(0, 8.8)
ax.set_ylim(-0.6, len(cells) - 0.2)
ax.set_xlabel("Score ÷ tier-3 threshold  (dot: one evaluation seed, diamond: mean)")
ax.grid(axis="y", visible=False)
save(fig, "fig1_final_acceptance.png")

# 2. Cylinder: CPU fine-tuning from two GPU parents (evaluations/research_20261110/training_replications_240.md)
labels = ["GPU parent", "CPU seed 1", "CPU seed 2", "CPU seed 3"]
p1 = [5.615625, 6.668750, 6.603125, 6.537500]
p2 = [5.456250, 6.665625, 6.750000, 6.628125]
d1 = [162, 80, 74, 80]
d2 = [164, 57, 66, 73]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=False)
x = np.arange(4)
for ax, vals, title, colors in [
    (axes[0], (p1, p2), "Goals per episode", None),
    (axes[1], (d1, d2), "Dropped episodes (of 320)", None),
]:
    b1 = ax.bar(x - 0.2, vals[0], 0.38, color=BLUE, label="GPU run 1 (→ submitted v3)", edgecolor="white", linewidth=2)
    b2 = ax.bar(x + 0.2, vals[1], 0.38, color=ORANGE, label="GPU run 2", edgecolor="white", linewidth=2)
    fmt = "{:.2f}" if vals is (p1, p2) else "{:.0f}"
    bar_labels(ax, list(b1) + list(b2), "{:.2f}" if title.startswith("Goals") else "{:.0f}",
               dy=0.05 if title.startswith("Goals") else 2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", visible=False)
axes[0].set_ylim(0, 7.8)
axes[1].set_ylim(0, 185)
handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
save(fig, "fig2_cylinder_cpu_finetune.png")

# 3. P2 per-object results at equal sample budget (p2_replication_265.json, replication_289.json)
objs = ["ball", "cube", "cylinder"]
p2rows = {
    "1024 envs, seed 1 (baseline)": [24.344, 11.491, 11.269],
    "1024 envs, seed 2 (baseline)": [24.303, 11.300, 14.331],
    "2048 envs, seed 1 (submitted)": [24.019, 11.081, 13.628],
    "2048 envs, seed 2": [22.906, 9.956, 12.450],
}
fig, ax = plt.subplots(figsize=(7.2, 3.2))
w = 0.2
cols = [LIGHTGRAY, GRAY, BLUE, "#86b6ef"]
for k, (name, vals) in enumerate(p2rows.items()):
    b = ax.bar(np.arange(3) + (k - 1.5) * w, vals, w * 0.95, color=cols[k], label=name, edgecolor="white", linewidth=1.5)
    bar_labels(ax, b, "{:.1f}", dy=0.3)
ax.set_xticks(np.arange(3))
ax.set_xticklabels(objs)
ax.set_ylabel("goals per episode")
ax.set_ylim(0, 29)
ax.grid(axis="x", visible=False)
ax.legend(fontsize=8, ncol=2, loc="upper right")
save(fig, "fig3_p2_per_object_v3_historical.png")

# 4. P3 public scenarios (p3_v3_public_gate_316.json)
scen = ["in_range", "light", "heavy", "slippery", "sticky", "off_center", "weak_motor", "strong_motor", "standard\n(graded)"]
v2 = [24.578, 25.391, 13.719, 15.531, 25.828, 20.562, 17.938, 23.344, 17.438]
s1 = [24.141, 24.406, 16.969, 18.984, 26.188, 19.344, 17.531, 24.109, 17.438]
s2 = [23.406, 27.688, 15.547, 17.703, 25.219, 19.078, 18.766, 24.594, 18.078]
fig, ax = plt.subplots(figsize=(8.4, 3.3))
x = np.arange(len(scen))
for k, (vals, name, c) in enumerate([(v2, "RMA student (v2)", GRAY), (s1, "asymmetric PPO, seed 1 (submitted)", BLUE),
                                      (s2, "asymmetric PPO, seed 2", "#86b6ef")]):
    ax.bar(x + (k - 1) * 0.27, vals, 0.26, color=c, label=name, edgecolor="white", linewidth=1.5)
ax.set_xticks(x)
ax.set_xticklabels(scen, fontsize=8.5)
ax.set_ylabel("goals per episode (seed 0, 64 ep.)")
ax.set_ylim(0, 31)
ax.grid(axis="x", visible=False)
ax.legend(fontsize=8, ncol=3, loc="upper left")
save(fig, "fig4_p3_public.png")

# 5. P3 custom stress, normalized score (p3_v3_stress_comparison_316.json)
st = ["mass_low", "mass_high", "friction_low", "friction_high", "gain_low", "gain_high", "com_corner_6", "com_corner_1",
      "com_corner_5", "com_corner_3", "light_sticky_strong", "light_slippery_weak", "heavy_sticky_strong", "all_extremes_heavy"]
nv2 = [0.887, 0.341, 1.000, 1.000, 0.957, 0.805, 0.889, 0.802, 0.908, 1.000, 1.000, 0.926, 0.630, 0.429]
nv3 = [0.881, 0.993, 0.774, 1.000, 0.993, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 0.656, 0.875, 0.429]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
y = np.arange(len(st))[::-1]
for yi, a, b in zip(y, nv2, nv3):
    ax.plot([a, b], [yi, yi], color=LIGHTGRAY, linewidth=2, zorder=1)
ax.scatter(nv2, y, s=50, color=GRAY, label=f"RMA student (v2), mean {np.mean(nv2):.3f}", zorder=3, edgecolor="white", linewidth=1)
ax.scatter(nv3, y, s=50, color=BLUE, label=f"asymmetric PPO (v3), mean {np.mean(nv3):.3f}", zorder=4, edgecolor="white", linewidth=1)
ax.set_yticks(y)
ax.set_yticklabels(st, fontsize=8.5)
ax.set_xlim(0.25, 1.08)
ax.set_xlabel("normalized score = clip((policy − ignores) / (reads − ignores), 0, 1)")
ax.legend(fontsize=8.5, loc="lower center", ncol=2, bbox_to_anchor=(0.45, 1.0))
ax.grid(axis="y", visible=False)
save(fig, "fig5_p3_stress.png")

# 6. Imitation learning on the ball (ilv2_current_comparison.json, replication_289.json)
methods = ["PPO from scratch\n65k", "PPO from scratch\n262k", "BC clipped\n65k", "BC raw\n65k", "DAgger clipped\n65k",
           "DAgger raw\n65k", "DAgger clipped\n262k (1 seed)", "DAgger raw\n262k"]
gpe = [0.014, 0.022, 11.600, 12.856, 12.359, 13.852, 13.853, 14.638]
drop = [99.1, 77.3, 18.1, 20.8, 15.5, 11.4, 7.5, 6.7]
fig, ax = plt.subplots(figsize=(9.6, 3.5))
cols = [LIGHTGRAY, LIGHTGRAY, "#86b6ef", "#86b6ef", BLUE, BLUE, BLUE, BLUE]
b = ax.bar(np.arange(len(methods)), gpe, 0.62, color=cols, edgecolor="white", linewidth=2)
for bi in b:
    h = bi.get_height()
    if h > 3:
        ax.text(bi.get_x() + bi.get_width() / 2, h - 0.5, f"{h:.2f}", ha="center", va="top", fontsize=8.5,
                color="white", fontweight="bold")
    else:
        ax.text(bi.get_x() + bi.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
ax.axhline(14.578, color=ORANGE, linewidth=1.8)
ax.text(len(methods) - 0.6, 15.1, "PPO expert (147M samples): 14.58", ha="right", fontsize=8.5, color=INK2)
ax.set_xticks(np.arange(len(methods)))
ax.set_xticklabels([f"{m}\ndrop {d:.0f}%" for m, d in zip(methods, drop)], fontsize=7.8)
ax.set_ylabel("goals per episode (5 seeds)")
ax.set_ylim(0, 19)
ax.grid(axis="x", visible=False)
save(fig, "fig6_il_ball.png")

# 7. Multi-object distillation, worst-object score (il_followup_305.json, il_dapg_3k_316.json)
names = ["PPO from scratch\n147M (2 seeds)", "DAgger raw 1×\n(65k/object)", "DAgger raw 4×\n(2 seeds)", "DAgger raw 8×\n(3 seeds)",
         "DAgger raw 16×", "8× + demo-loss PPO\n3,000 iter."]
vals = [(5.103 + 4.872) / 2, 2.634, (5.559 + 5.325) / 2, (5.641 + 5.634 + 5.659) / 3, 5.459, (4.550 + 4.569) / 2]
cols = [GRAY, "#86b6ef", "#86b6ef", BLUE, "#86b6ef", LIGHTGRAY]
fig, ax = plt.subplots(figsize=(8.0, 3.2))
b = ax.bar(np.arange(len(names)), vals, 0.6, color=cols, edgecolor="white", linewidth=2)
bar_labels(ax, b, "{:.2f}", dy=0.08)
ax.set_xticks(np.arange(len(names)))
ax.set_xticklabels(names, fontsize=8)
ax.set_ylabel("worst-object goals per episode\n(mean of 5 seeds)")
ax.set_ylim(0, 6.8)
ax.grid(axis="x", visible=False)
save(fig, "fig7_il_multi.png")
# 8. Training curves of the submitted runs (records/report_rewrite/data/*.csv, curve_manifest.json;
#    P2 v5 from export_p2_v5_curve.py -> data/p2_v5.csv, curve_manifest_p2_v5.json)
import csv
DATA = eval_dir / "report_sources_20261115" / "curves"
panels = [("p1_ball_v3.csv", "P1 ball (v3)"), ("p1_cube_v2.csv", "P1 cube (v2)"), ("p1_cylinder_v3.csv", "P1 cylinder (v3)"),
          ("p2_v5.csv", "P2 mixed pool (v5)"), ("p3_asym_v3.csv", "P3 asymmetric PPO (v3)")]
fig, axes = plt.subplots(1, 5, figsize=(13.5, 2.9), gridspec_kw={"wspace": 0.28})
for ax, (fname, title) in zip(axes, panels):
    rows = [r for r in csv.DictReader(open(DATA / fname, newline="")) if r["goals_reached"]]
    xs = np.array([float(r["cumulative_env_steps"]) for r in rows]) / 1e6
    ys = np.array([float(r["goals_reached"]) for r in rows])
    segs = [r["segment"] for r in rows]
    k = 25
    smooth = np.full(len(ys), np.nan)
    starts = [0] + [i for i in range(1, len(segs)) if segs[i] != segs[i - 1]] + [len(segs)]
    for a, z in zip(starts[:-1], starts[1:]):
        seg = ys[a:z]
        kk = min(k, max(1, len(seg) // 4))
        sm = np.convolve(seg, np.ones(kk) / kk, mode="valid")
        smooth[a + kk // 2: a + kk // 2 + len(sm)] = sm
    ax.plot(xs, ys, color=LIGHTGRAY, linewidth=0.8)
    ax.plot(xs, smooth, color=BLUE, linewidth=2)
    for i in range(1, len(segs)):
        if segs[i] != segs[i - 1]:
            ax.axvline(xs[i], color=ORANGE, linewidth=1.4, linestyle="--")
            label = "CPU fine-tune" if "cyl" in fname else "resumed"
            ax.text(xs[i], ax.get_ylim()[1] * 0.04, label + " ", color=INK2, fontsize=7.5, ha="right")
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.set_xlabel("environment steps (millions)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("training goals per episode", fontsize=8.5)
save(fig, "fig8_training_curves.png")
print("written", sorted(p.name for p in OUT.glob("*.png")))

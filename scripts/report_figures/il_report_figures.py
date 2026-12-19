"""Statistics and figures for report Section 6 (imitation learning from a simulated expert).

Reads only files tracked in the repository. Run from the repository root:
    py -3.12 scripts/report_figures/il_report_figures.py
Writes PNGs to figures/il/ and a statistics JSON to evaluations/report_sources_20261115/il/.
Style follows records/report_rewrite/make_figures.py (same colours, fonts and spines).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
EV = ROOT / "evaluations" / "research_20261110"
SRC = ROOT / "evaluations" / "report_sources_20261115" / "il"
OUT = ROOT / "figures" / "il"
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
SEEDS = (0, 100, 200, 300, 400)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def episodes(path, base):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    eps = d["metrics"]["episodes"]
    return [(base + e["round_index"], e["goals_reached"], bool(e["dropped"])) for e in eps]


def run(pattern):
    """All 320 episodes of one trained policy on the five evaluation seeds."""
    rows = []
    for s in SEEDS:
        rows += episodes(pattern.format(seed=s), s)
    return rows


def clusters(rows):
    by = {}
    for c, g, dr in rows:
        by.setdefault(c, []).append((g, dr))
    return [np.array(v, dtype=float) for v in by.values()]


def boot_mean(runs, rng, reps=10000):
    """Cluster bootstrap of the pooled mean; clusters are 16-episode round seeds, resampled within each run."""
    cl = [clusters(r) for r in runs]
    out = np.empty(reps)
    for i in range(reps):
        tot, n = 0.0, 0
        for c in cl:
            pick = rng.integers(0, len(c), len(c))
            for j in pick:
                tot += c[j][:, 0].sum(); n += len(c[j])
        out[i] = tot / n
    return out


def summarise(runs):
    allr = [x for r in runs for x in r]
    g = np.array([x[1] for x in allr], float); dr = np.array([x[2] for x in allr], float)
    per_run = [float(np.mean([x[1] for x in r])) for r in runs]
    per_run_drop = [float(np.mean([x[2] for x in r])) for r in runs]
    return dict(mean=float(g.mean()), drop=float(dr.mean()), episodes=len(allr), per_run=per_run, per_run_drop=per_run_drop)


rng = np.random.default_rng(20261115)
R = {
    "expert_v2": [run(str(EV / "p1_ball_t1all_seed{seed}.json"))],
    "ppo_65k": [run(str(EV / f"ilv2_ppo_s{t}_65536_seed{{seed}}.json")) for t in (1, 2)],
    "ppo_262k": [run(str(EV / f"ilv2_ppo_s{t}_262144_seed{{seed}}.json")) for t in (1, 2)],
    "bc_raw_65k": [run(str(EV / f"ilv2_s{t}_bc_seed{{seed}}.json")) for t in (1, 2)],
    "bc_clip_65k": [run(str(EV / f"ilv2_s{t}_bcclip_seed{{seed}}.json")) for t in (1, 2)],
    "dag_raw_65k": [run(str(EV / f"ilv2_s{t}_dag_seed{{seed}}.json")) for t in (1, 2)],
    "dag_clip_65k": [run(str(EV / f"ilv2_s{t}_dagclip_seed{{seed}}.json")) for t in (1, 2)],
    "dag_clip_262k": [run(str(EV / "ilv2_s1_dagclip_262k_seed{seed}.json"))],
    "dag_raw_262k": [run(str(SRC / f"ilc_raw262k278_s{t}_seed{{seed}}.json")) for t in (1, 2)],
}
stats = {"method": "Pooled mean over training seeds x five evaluation seeds (0,100,200,300,400) x 64 episodes. "
                   "95% interval: bootstrap over 16-episode round-seed clusters (20 per run), resampled within each run, "
                   "10,000 draws, rng seed 20261115. Evaluation noise only; training-seed variation is not included.",
         "groups": {}, "differences": {}}
boots = {}
for k, runs in R.items():
    s = summarise(runs)
    b = boot_mean(runs, rng)
    boots[k] = b
    s["ci95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    stats["groups"][k] = s

for a, b in [("dag_raw_65k", "bc_raw_65k"), ("bc_raw_65k", "bc_clip_65k"), ("dag_raw_65k", "dag_clip_65k"),
             ("dag_raw_262k", "dag_raw_65k"), ("dag_raw_262k", "expert_v2"), ("dag_raw_262k", "dag_clip_262k")]:
    d = boots[a] - boots[b]
    stats["differences"][f"{a} - {b}"] = dict(
        diff=stats["groups"][a]["mean"] - stats["groups"][b]["mean"],
        ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
(SRC / "il_ball_statistics_20261115.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
for k, v in stats["groups"].items():
    print(f"{k:14s} {v['mean']:7.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] drop {v['drop']*100:5.1f}% runs {np.round(v['per_run'],3)}")
for k, v in stats["differences"].items():
    print(f"{k:30s} {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")

G = stats["groups"]

# ---- Figure 17a: v1 pilot, ranking on evaluation seed 0 vs seed 17 (one training seed) ----
pilot = {  # file: (seed 0, seed 17)
    "BC, raw labels": ("il_bc_65536.json", "il_bc_raw_65536_seed17.json"),
    "BC, clipped labels": ("il_bc_clipped_65536.json", "il_bc_clipped_65536_seed17.json"),
    "DAgger, raw labels": ("il_dagger_65536.json", "il_dagger_65536_seed17.json"),
    "DAgger, clipped labels": ("il_dagger_clipped_65536.json", "il_dagger_clipped_65536_seed17.json"),
}
col = {"BC, raw labels": AQUA, "BC, clipped labels": AQUA, "DAgger, raw labels": BLUE, "DAgger, clipped labels": BLUE}
ls = {"BC, raw labels": "-", "BC, clipped labels": "--", "DAgger, raw labels": "-", "DAgger, clipped labels": "--"}
fig, ax = plt.subplots(figsize=(5.6, 3.4))
ends, starts = [], []
for name, (f0, f17) in pilot.items():
    y = [json.loads((EV / f).read_text())["metrics"]["summary"]["goals_per_episode"] for f in (f0, f17)]
    ax.plot([0, 1], y, ls[name], color=col[name], linewidth=2, marker="o", markersize=8,
            markerfacecolor=col[name] if "raw" in name else "white", markeredgewidth=2)
    starts.append((y[0], name)); ends.append((y[1], name))


def spread(items, gap=0.2):
    items = sorted(items)
    pos = [items[0][0]]
    for yv, _ in items[1:]:
        pos.append(max(yv, pos[-1] + gap))
    return list(zip(items, pos))


for (yv, name), ly in spread(starts):
    ax.text(-0.05, ly, f"{yv:.2f}", ha="right", va="center", fontsize=8.5, color=INK2)
for (yv, name), ly in spread(ends):
    ax.text(1.05, ly, f"{yv:.2f}  {name}", ha="left", va="center", fontsize=8.5, color=INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(["evaluation seed 0", "evaluation seed 17"])
ax.set_xlim(-0.35, 1.9); ax.set_ylim(6, 9.8)
ax.set_ylabel("goals per episode (64 episodes)")
ax.grid(axis="x", visible=False)
ax.spines["bottom"].set_visible(False)
save(fig, "fig_il_pilot_reversal.png")

# ---- Figure 17b: goals vs new samples (log), expert cost marked ----
fu = json.loads((EV / "il_followup_296.json").read_text())["ball_ppo"]
fig, ax = plt.subplots(figsize=(8.6, 4.2))
def pts(xs, runs_means, color, marker, filled, label):
    for x, ms in zip(xs, runs_means):
        ax.scatter([x] * len(ms), ms, s=22, color=color, alpha=0.55, zorder=3,
                   facecolors=color if filled else "white", edgecolors=color, linewidths=1.2)
    m = [np.mean(v) for v in runs_means]
    ax.plot(xs, m, color=color, linewidth=2, linestyle="-" if filled else "--", zorder=2)
    ax.scatter(xs, m, s=70, marker=marker, zorder=4, facecolors=color if filled else "white",
               edgecolors=color, linewidths=2, label=label)
ppo_x = [65536, 262144, 7372800]
ppo_runs = [G["ppo_65k"]["per_run"], G["ppo_262k"]["per_run"],
            [fu["scratch_default"]["s1"]["final_mean_goals"], fu["scratch_default"]["s2"]["final_mean_goals"]]]
pts(ppo_x, ppo_runs, GRAY, "s", True, "PPO from scratch")
pts([65536], [G["bc_raw_65k"]["per_run"]], AQUA, "o", True, "BC, raw labels")
pts([65536], [G["bc_clip_65k"]["per_run"]], AQUA, "o", False, "BC, clipped labels")
pts([65536, 262144], [G["dag_raw_65k"]["per_run"], G["dag_raw_262k"]["per_run"]], BLUE, "D", True, "DAgger, raw labels")
pts([65536, 262144], [G["dag_clip_65k"]["per_run"], G["dag_clip_262k"]["per_run"]], BLUE, "D", False,
    "DAgger, clipped labels (262k: one seed)")
ax.scatter([147456000], [G["expert_v2"]["mean"]], s=150, marker="*", color=ORANGE, zorder=5, label="PPO expert (ball v2)")
ax.axhline(G["expert_v2"]["mean"], color=ORANGE, linewidth=1.2, linestyle=":", zorder=1)
ax.set_xscale("log")
ax.set_xlim(3e4, 4e8)
ax.set_ylim(-0.8, 17)
ax.set_xlabel("new environment samples used by this policy (log scale)")
ax.set_ylabel("goals per episode (5 evaluation seeds)")
ax.text(147456000, G["expert_v2"]["mean"] - 1.3, "expert: 147.5M samples, 14.58", ha="center", fontsize=8.5, color=INK2)
ax.text(7372800, 5.6, "PPO, 7.4M samples:\n4.52 and 0.82", ha="center", fontsize=8.5, color=INK2)
ax.text(262144, 15.6, "DAgger raw, 262k: 14.64", ha="center", fontsize=8.5, color=INK2)
ax.annotate("", xy=(147456000, 1.0), xytext=(262144, 1.0),
            arrowprops=dict(arrowstyle="<->", color=INK2, linewidth=1))
ax.text(6.2e6, 1.35, "the student's total cost includes the expert's 147.5M", ha="center", fontsize=8.5, color=INK2)
ax.legend(fontsize=8.3, loc="center left", bbox_to_anchor=(1.0, 0.5))
save(fig, "fig_il_ball_samples.png")

# ---- Figure 17c: drop rate per method, with seed dots and cluster intervals ----
order = [("PPO from scratch, 65k", "ppo_65k", GRAY, True), ("PPO from scratch, 262k", "ppo_262k", GRAY, True),
         ("BC clipped, 65k", "bc_clip_65k", AQUA, False), ("BC raw, 65k", "bc_raw_65k", AQUA, True),
         ("DAgger clipped, 65k", "dag_clip_65k", BLUE, False), ("DAgger raw, 65k", "dag_raw_65k", BLUE, True),
         ("DAgger clipped, 262k (1 seed)", "dag_clip_262k", BLUE, False), ("DAgger raw, 262k", "dag_raw_262k", BLUE, True),
         ("PPO expert, 147.5M", "expert_v2", ORANGE, True)]
drop_ci = {}
for _, k, _, _ in order:
    cl = [clusters(r) for r in R[k]]
    b = np.empty(4000)
    for i in range(4000):
        tot = n = 0
        for c in cl:
            for j in rng.integers(0, len(c), len(c)):
                tot += c[j][:, 1].sum(); n += len(c[j])
        b[i] = tot / n
    drop_ci[k] = (np.percentile(b, 2.5) * 100, np.percentile(b, 97.5) * 100)
stats["drop_ci95_percent"] = {k: list(map(float, v)) for k, v in drop_ci.items()}
(SRC / "il_ball_statistics_20261115.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
fig, ax = plt.subplots(figsize=(7.6, 4.0))
y = np.arange(len(order))[::-1]
for yi, (lab, k, c, filled) in zip(y, order):
    v = G[k]["drop"] * 100
    ax.barh(yi, v, 0.6, color=c if filled else "white", edgecolor=c, linewidth=2)
    lo, hi = drop_ci[k]
    ax.plot([lo, hi], [yi, yi], color=INK, linewidth=1.2, zorder=4)
    for pr in G[k]["per_run_drop"]:
        ax.scatter(pr * 100, yi, s=18, color=INK2, zorder=5)
    ax.text(max(hi, v) + 1.5, yi, f"{v:.1f}%", va="center", fontsize=8.5, color=INK2)
ax.set_yticks(y); ax.set_yticklabels([o[0] for o in order], fontsize=8.5)
ax.set_xlim(0, 110)
ax.set_xlabel("episodes that end with the ball dropped (%)")
ax.grid(axis="y", visible=False)
save(fig, "fig_il_ball_drops.png")

# ---- Figure 18b: multi-object per-object goals and drop rates ----
f296 = json.loads((EV / "il_followup_296.json").read_text())["multi_so3"]
f300 = json.loads((EV / "il_followup_300.json").read_text())["multi_so3"]
f305 = json.loads((EV / "il_followup_305.json").read_text())["completed_grids"]
f316 = json.loads((EV / "il_dapg_3k_316.json").read_text())["grids"]
groups = [
    ("PPO from scratch\n147.5M (2 seeds)", [f316["ppo_3k_s1"], f316["ppo_3k_s2"]]),
    ("DAgger 1×\n(1 seed)", [f296["raw_1x_s1"]]),
    ("DAgger 4×\n(2 seeds)", [f296["raw_4x_s1"], f300["raw_4x_s2"]]),
    ("DAgger 8×\n(3 seeds)", [f305["raw_8x_s1"], f305["raw_8x_s2"], f305["raw_8x_s3"]]),
    ("DAgger 16×\n(1 seed)", [f305["raw_16x_s1"]]),
    ("8× + demo-loss\nPPO, 1,000 it.", [f305["demo_1k_s1"], f305["demo_1k_s2"]]),
    ("8× + demo-loss\nPPO, 3,000 it.", [f316["demo_3k_s1"], f316["demo_3k_s2"]]),
]
objs = [("ball", BLUE), ("cube", ORANGE), ("cylinder", AQUA)]
multi_table = {}
fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.4), sharex=True)
x = np.arange(len(groups)); w = 0.26
for oi, (o, c) in enumerate(objs):
    gm, dm, gtop, dtop = [], [], [], []
    for name, gs in groups:
        vals = [g["metrics"]["objects"][o]["mean_goals"] for g in gs]
        drs = [g["metrics"]["objects"][o]["drop_rate"] * 100 for g in gs]
        gm.append(np.mean(vals)); dm.append(np.mean(drs)); gtop.append(max(vals)); dtop.append(max(drs))
        multi_table.setdefault(name.replace("\n", " "), {})[o] = dict(goals=float(np.mean(vals)), drop=float(np.mean(drs)),
                                                                     goals_per_seed=vals)
        for v, d in zip(vals, drs):
            axes[0].scatter(x[groups.index((name, gs))] + (oi - 1) * w, v, s=10, color=INK2, zorder=4)
            axes[1].scatter(x[groups.index((name, gs))] + (oi - 1) * w, d, s=10, color=INK2, zorder=4)
    b0 = axes[0].bar(x + (oi - 1) * w, gm, w * 0.92, color=c, label=o, edgecolor="white", linewidth=1.5)
    b1 = axes[1].bar(x + (oi - 1) * w, dm, w * 0.92, color=c, label=o, edgecolor="white", linewidth=1.5)
    for bi, v, t in zip(b0, gm, gtop):
        axes[0].text(bi.get_x() + bi.get_width() / 2, t + 0.3, f"{v:.1f}", ha="center", fontsize=7.2, color=INK2)
    for bi, v, t in zip(b1, dm, dtop):
        axes[1].text(bi.get_x() + bi.get_width() / 2, t + 2.5, f"{v:.0f}", ha="center", fontsize=7.2, color=INK2)
axes[0].set_ylabel("goals per episode\n(5 evaluation seeds)")
axes[1].set_ylabel("drop rate (%)")
axes[0].set_ylim(0, 12.5); axes[1].set_ylim(0, 100)
axes[0].legend(fontsize=8.5, ncol=3, loc="upper left")
axes[0].set_title("(a) goals per object", loc="left", fontsize=10)
axes[1].set_title("(b) drop rate per object", loc="left", fontsize=10)
axes[1].set_xticks(x); axes[1].set_xticklabels([g[0] for g in groups], fontsize=8)
for a in axes:
    a.grid(axis="x", visible=False)
save(fig, "fig_il_multi_per_object.png")
stats["multi_per_object"] = multi_table
(SRC / "il_ball_statistics_20261115.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
for k, v in multi_table.items():
    print(k, {o: (round(v[o]["goals"], 2), round(v[o]["drop"], 1)) for o in v})

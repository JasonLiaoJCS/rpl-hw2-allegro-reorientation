"""Data charts for report sections that had only tables.

Every number below is copied from the table or text of report.md that the chart sits next to
(or from the cited JSON under evaluations/ / records/research_plan/results). Run with any Python
that has matplotlib:  python scripts/report_charts.py   -> figures/charts/*.png
"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parents[1] / "figures" / "charts"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, LIGHT, ORANGE, GREEN = "#2a78d6", "#86b5ef", "#d9622b", "#2E8B57"
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})


def title(ax, s):
    ax.set_title(s, loc="left", fontsize=10, color=INK)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def bars(ax, labels, vals, color=BLUE, fmt="{:.2f}", lows=None, hl=None, horizontal=False):
    x = np.arange(len(vals))
    cols = [color if (hl is None or i in hl) else LIGHT for i in range(len(vals))]
    if horizontal:
        ax.barh(x, vals, color=cols, height=0.6)
        for i, v in enumerate(vals):
            ax.text(v, i, " " + fmt.format(v), va="center", fontsize=8.5, color=INK)
        ax.set_yticks(x, labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, lw=0.6)
    else:
        ax.bar(x, vals, color=cols, width=0.62)
        for i, v in enumerate(vals):
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=8.5, color=INK)
        if lows is not None:
            ax.scatter(x, lows, marker="_", s=260, color=INK, zorder=3, label="lowest evaluation seed")
        ax.set_xticks(x, labels, fontsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def seeds_panel(ax, data, ylabel, gap, fmt="{:.2f}"):
    """One column per variant: each training seed as a dot, the mean ± SD as a diamond."""
    for i, (k, v) in enumerate(data.items()):
        ax.scatter([i] * len(v), v, color=BLUE, s=36, zorder=3)
        groups = []  # seeds whose points overlap share one label
        for s, y in sorted(enumerate(v), key=lambda t: t[1]):
            if groups and y - groups[-1][1] < gap / 6:
                groups[-1][0].append(s + 1)
            else:
                groups.append([[s + 1], y])
        placed = []
        for seeds, y in groups:
            yl = y if not placed or y - placed[-1] > gap else placed[-1] + gap
            placed.append(yl)
            name = f"seed {seeds[0]}" if len(seeds) == 1 else "seeds " + ", ".join(map(str, seeds))
            ax.text(i + 0.08, yl, name, fontsize=7.5, color=MUTED, va="center")
        m, sd = np.mean(v), np.std(v, ddof=1)
        ax.errorbar(i - 0.15, m, yerr=sd, fmt="D", color=ORANGE, ms=6, capsize=4)
        ax.text(i - 0.2, m, (fmt + " ± " + fmt + " ").format(m, sd), ha="right", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(data)), list(data), fontsize=8.5); ax.set_xlim(-0.9, len(data) - 0.4)
    ax.set_ylabel(ylabel); ax.grid(axis="y", color=GRID, lw=0.6)


# 2.3 Stage 1: five training seeds per variant on the yaw cylinder and the yaw cube, evaluation seed 0.
# Cylinder: records/research_plan/results/s1_cyl_{A,B,C}[_s2.._s5].json (B seed 4 = s1_cyl_B_s4r).
# Cube: s1_cube_{A,B,C}[_s2.._s5].json; the summary with source hashes is
# evaluations/report_sources/p1_stage1_cube.json.
def stage1():
    cyl = {"A: packaged": [4.969, 10.469, 5.625, 11.609, 9.281], "B: + progress": [8.422, 7.328, 3.922, 7.797, 7.813],
           "C: B + asym. critic": [6.547, 5.484, 6.688, 8.516, 5.344]}
    cube = {"A: packaged": [3.953, 3.797, 3.672, 4.844, 4.609], "B: + progress": [3.188, 4.438, 3.844, 4.188, 3.672],
            "C: B + asym. critic": [3.422, 3.781, 3.469, 4.891, 5.047]}
    cube_drop = {"A: packaged": [31.2, 37.5, 17.2, 53.1, 45.3], "B: + progress": [62.5, 62.5, 54.7, 75.0, 65.6],
                 "C: B + asym. critic": [70.3, 73.4, 73.4, 73.4, 62.5]}
    fig, ax = plt.subplots(1, 3, figsize=(14.4, 3.6))
    seeds_panel(ax[0], cyl, "goals per episode", 0.32)
    title(ax[0], "(a) Yaw cylinder: goals (diamond: mean ± SD)")
    seeds_panel(ax[1], cube, "goals per episode", 0.13)
    title(ax[1], "(b) Yaw cube: goals")
    seeds_panel(ax[2], cube_drop, "drop rate (%)", 3.2, fmt="{:.0f}")
    ax[2].set_ylim(0, 85); title(ax[2], "(c) Yaw cube: drop rate")
    save(fig, "chart_p1_stage1.png")


# 2.4 Round 2
def round2():
    lab = ["C\ncontrol", "vel", "big", "smooth", "horizon", "all"]
    mean = [3.00, 2.92, 3.56, 3.24, 3.84, 4.50]; low = [2.53, 2.62, 3.08, 2.94, 3.17, 4.31]; drop = [63, 63, 49, 58, 43, 35]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3))
    bars(ax[0], lab, mean, lows=low, hl=[5]); ax[0].legend(fontsize=8, frameon=False, loc="upper left")
    ax[0].set_ylabel("goals per episode"); ax[0].set_ylim(0, 5.3); title(ax[0], "(a) SO(3) cylinder goals, mean of 5 seeds")
    bars(ax[1], lab, drop, fmt="{:.0f}%", hl=[5]); ax[1].set_ylabel("drop rate (%)"); ax[1].set_ylim(0, 75)
    title(ax[1], "(b) Drop rate, mean of 5 seeds")
    save(fig, "chart_p1_round2.png")


# 2.6 model evolution
def evolution():
    rows = [("ball", ["v1*", "v2", "v3"], [9.88, 14.58, 15.01], [np.nan, 14.41, 14.63], 5.0, 2),
            ("cube", ["v1", "v2"], [5.74, 6.41], [5.16, 5.61], 1.5, 1),
            ("cylinder", ["v1*", "v2", "v3"], [4.50, 5.62, 6.67], [np.nan, 5.34, 6.47], 1.5, 2)]
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.2))
    for a, (obj, lab, m, lo, thr, sub) in zip(ax, rows):
        bars(a, lab, m, lows=lo, hl=[sub])
        a.axhline(thr, color=ORANGE, lw=1.2, ls="--"); a.text(-0.45, thr * 1.04 + 0.05, f"tier 3: {thr}", ha="left", va="bottom", fontsize=8, color=ORANGE)
        a.set_ylim(0, max(m) * 1.2); title(a, f"{obj} (dark = submitted)")
    ax[0].set_ylabel("goals per episode"); ax[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.text(0.01, 0.01, "* seed 0 only (no lowest seed)", fontsize=7.5, color=MUTED)
    save(fig, "chart_p1_evolution.png")


# 2.8 throughput
def throughput():
    lab = ["CPU MuJoCo,\nCPU update", "CPU MuJoCo,\nCUDA update", "MuJoCo Warp (GPU),\nCUDA update"]
    lo = [8700, 18100, 27000]; hi = [8700, 18900, 30000]
    fig, ax = plt.subplots(figsize=(7.6, 2.6))
    y = np.arange(3)
    ax.barh(y, hi, color=[LIGHT, LIGHT, BLUE], height=0.55)
    for i in range(3):
        ax.text(hi[i], i, f"  {lo[i]:,}" + (f"–{hi[i]:,}" if hi[i] != lo[i] else ""), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, lab, fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0, 38000)
    ax.set_xlabel("environment steps per second (yaw ball, 4096 envs)"); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    save(fig, "chart_p1_throughput.png")


# 3.2-3.5 P2 budget
def p2_budget():
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    pk_x, pk_y = [9.8, 36.9, 113.1, 147.5], [1.22, 5.31, 9.04, 11.08]
    ax.plot(pk_x, pk_y, "-o", color=BLUE, lw=2, label="packaged recipe (our run, 2048 envs from 113M on)")
    for x, y in zip(pk_x, pk_y):
        ax.text(x, y + 0.35, f"{y:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.scatter([9.8] * 3 + [36.9], [1.13, 1.38, 1.38, 3.35], marker="s", color=ORANGE, zorder=3, label="extra structure (history, gated)")
    ax.scatter([147.5] * 3, [10.59, 11.30, 9.96], marker="^", color=GREEN, zorder=3, label="other 147.5M runs (1024-env baseline ×2, 2048 seed 2)")
    ax.set_xscale("log"); ax.set_xticks([10, 30, 100, 150], ["10M", "30M", "100M", "150M"])
    ax.set_xlabel("training samples"); ax.set_ylabel("worst object, goals per episode")
    ax.axhline(2.0, color=MUTED, lw=1, ls=":"); ax.text(10.5, 2.15, "tier 3: 2.0", fontsize=8, color=MUTED)
    ax.grid(color=GRID, lw=0.6); ax.legend(fontsize=8, frameon=False, loc="upper left"); ax.set_ylim(0, 13.5)
    save(fig, "chart_p2_budget.png")


# 3.4 reward ablation
def p2_ablation():
    lab = ["packaged", "all three\nterms", "+ progress", "+ drop\npenalty", "+ action-rate\npenalty"]
    m = [4.29, 0.94, 3.95, 4.01, 0.58]; lo = [3.75, 0.64, 3.14, 3.00, 0.47]
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    bars(ax, lab, m, lows=lo, hl=[0, 2, 3])
    ax.axhline(2.14, color=ORANGE, lw=1.2, ls="--"); ax.text(4.45, 2.2, "failure cut-off 2.14 (half of packaged)", ha="right", fontsize=8, color=ORANGE)
    ax.set_ylabel("worst object, mean of 5 seeds"); ax.legend(fontsize=8, frameon=False, loc="upper right"); ax.set_ylim(0, 5.2)
    save(fig, "chart_p2_ablation.png")


# 3.7 object-identity probe
def p2_probe():
    lab = ["obs frame", "actor input", "hidden 1", "hidden 2", "hidden 3"]
    allst = [69.5, 71.5, 79.8, 77.2, 66.4]; first = [37.7, 39.2, 54.9, 48.0, 40.4]; late = [72.4, 74.3, 82.2, 80.0, 68.4]
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    x = range(5)
    for v, c, n, mk in ((late, BLUE, "after step 50", "o"), (allst, GREEN, "all steps", "s"), (first, ORANGE, "first 5 steps", "^")):
        ax.plot(x, v, "-" + mk, color=c, lw=2, label=n)
        ax.text(4.1, v[-1], n, va="center", fontsize=8, color=c)
    ax.axhline(33.3, color=MUTED, lw=1, ls=":"); ax.text(0, 35, "chance 33.3%", fontsize=8, color=MUTED)
    ax.set_xticks(x, lab); ax.set_xlim(-0.2, 4.9); ax.set_ylim(25, 90); ax.set_ylabel("object-identity probe accuracy (%)")
    ax.grid(color=GRID, lw=0.6)
    save(fig, "chart_p2_probe.png")


# 4.2-4.3 RMA and the physics intervention (evaluations/research_20261110/p3_training_range_diagnostic_305.json)
def p3_rma():
    cond = ["heavy", "light", "slippery", "weak motor", "heavy +\nslippery", "heavy +\nweak motor"]
    d = [0.609, 1.469, -2.156, -0.781, 2.391, 3.719]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3), gridspec_kw={"width_ratios": [1, 1.7]})
    bars(ax[0], ["RMA v1\nteacher", "RMA v1\nstudent", "RMA v2\nteacher", "RMA v2\nstudent"], [15.77, 10.44, 23.83, 17.59], hl=[2, 3])
    ax[0].set_ylabel("goals per episode"); title(ax[0], "(a) RMA v1 (CPU) vs v2 (GPU, 4× samples)")
    ax[1].bar(range(6), d, color=[BLUE if v >= 0 else ORANGE for v in d], width=0.6)
    for i, v in enumerate(d):
        ax[1].text(i, v + (0.12 if v >= 0 else -0.12), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, color=INK)
    ax[1].axhline(0, color=MUTED, lw=0.8)
    ax[1].axhline(1.0, color=MUTED, lw=1, ls="--", label="+1.0: worth pursuing (set in advance)")
    ax[1].axhline(0.875, color=INK, lw=1, ls=":", label="mean of the six: +0.88")
    ax[1].legend(fontsize=7.5, frameon=False, loc="upper left")
    ax[1].set_xticks(range(6), cond, fontsize=8); ax[1].set_ylim(-3, 4.5); ax[1].grid(axis="y", color=GRID, lw=0.6); ax[1].set_axisbelow(True)
    ax[1].set_ylabel("goals: true − nominal physics")
    title(ax[1], "(b) Same teacher, true vs nominal physics input")
    save(fig, "chart_p3_rma.png")


# 4.8 probes and history ablation
def p3_probe():
    rows = ["v3 last hidden (linear)", "v3 input (MLP)", "v3 hidden 1 (MLP)", "v3 hidden 2 (MLP)", "RMA v2 latent (linear)"]
    cols = ["mass", "friction", "COM x", "COM y", "COM z", "gain"]
    R = np.array([[0.04, 0.01, -0.02, -0.00, -0.02, 0.02], [0.11, -0.02, -0.07, 0.04, -0.05, 0.25],
                  [0.14, 0.00, -0.07, -0.03, -0.07, 0.18], [0.05, -0.02, -0.05, -0.02, -0.06, 0.04],
                  [0.16, 0.00, 0.00, -0.01, 0.01, 0.18]])
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})
    im = ax[0].imshow(np.clip(R, 0, None), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            ax[0].text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=8, color=INK)
    ax[0].set_xticks(range(6), cols, fontsize=8.5); ax[0].set_yticks(range(5), rows, fontsize=8)
    title(ax[0], "(a) Probe R² for each physics value (1 = fully readable)")
    cb = fig.colorbar(im, ax=ax[0], fraction=0.04); cb.ax.tick_params(labelsize=7)
    lab = ["real history", "current frame\n×10", "other episode,\nsame scenario", "other episode,\nother scenario"]
    v3 = [21.46, 9.22, 2.83, 2.71]; rma = [20.86, 9.76, 3.08, 3.38]
    x = np.arange(4); w = 0.38
    ax[1].bar(x - w / 2, v3, w, color=BLUE, label="submitted v3"); ax[1].bar(x + w / 2, rma, w, color=ORANGE, label="RMA v2")
    for i in range(4):
        ax[1].text(x[i] - w / 2, v3[i], f"{v3[i]:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax[1].text(x[i] + w / 2, rma[i], f"{rma[i]:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax[1].set_xticks(x, lab, fontsize=8); ax[1].set_ylabel("goals, mean of 8 public scenarios")
    ax[1].legend(fontsize=8, frameon=False); ax[1].grid(axis="y", color=GRID, lw=0.6); ax[1].set_axisbelow(True)
    title(ax[1], "(b) History given to the actor at test time")
    save(fig, "chart_p3_probe.png")


# 4.9 candidates long and aux (records/research_plan/研究大綱.md §7 16:50, #381, #403/#404)
def p3_candidates():
    sc = ["in_range", "light", "heavy", "slippery", "sticky", "off_center", "weak_motor", "strong_motor"]
    v3 = [23.773, 26.047, 16.258, 18.344, 25.703, 19.211, 18.148, 24.352]
    long_ = [27.922, 29.984, 20.383, 21.664, 30.719, 23.453, 20.844, 29.242]
    aux = [25.703, 28.992, 18.141, 20.234, 27.875, 21.648, 19.359, 26.734]
    st = ["mass_low", "mass_high", "friction_low", "friction_high", "gain_low", "gain_high", "com_corner_6", "com_corner_1",
          "com_corner_5", "com_corner_3", "light_sticky_strong", "light_slippery_weak", "heavy_sticky_strong", "all_extremes_heavy"]
    v3p = [0.881, 0.993, 0.774, 1, 0.993, 1, 1, 1, 1, 1, 1, 0.656, 0.875, 0.429]
    lp = [1, 1, 1, 1, 1, 1, 1, 1, 0.763, 1, 1, 1, 1, 0.0]
    ap = [1, 0.602, 0.850, 1, 1, 1, 0.911, 1, 1, 1, 1, 0.820, 0.756, 0.143]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(8); w = 0.38
    ax[0].bar(x - w / 2, np.array(long_) / v3 * 100, w, color=BLUE, label="long")
    ax[0].bar(x + w / 2, np.array(aux) / v3 * 100, w, color=ORANGE, label="aux")
    ax[0].axhline(100, color=INK, lw=0.9); ax[0].axhline(90, color=MUTED, lw=1, ls="--", label="gate: 90% of v3")
    ax[0].set_xticks(x, sc, rotation=35, ha="right", fontsize=8); ax[0].set_ylim(80, 130); ax[0].set_ylabel("two-seed mean, % of v3")
    ax[0].legend(fontsize=8, frameon=False, loc="upper left"); ax[0].grid(axis="y", color=GRID, lw=0.6); ax[0].set_axisbelow(True)
    title(ax[0], "(a) Check 1, public scenarios: both pass")
    y = np.arange(len(st))
    ax[1].barh(y - 0.2, np.array(lp) - v3p, 0.4, color=BLUE, label=f"long (mean {np.mean(lp):.3f})")
    ax[1].barh(y + 0.2, np.array(ap) - v3p, 0.4, color=ORANGE, label=f"aux (mean {np.mean(ap):.3f})")
    ax[1].axvline(-0.15, color=MUTED, lw=1, ls="--"); ax[1].text(-0.155, -0.9, "allowed drop −0.15", ha="right", fontsize=8, color=MUTED)
    ax[1].axvline(0, color=INK, lw=0.9)
    ax[1].set_yticks(y, st, fontsize=7.5); ax[1].invert_yaxis(); ax[1].set_xlim(-0.5, 0.4)
    ax[1].set_xlabel("normalised score minus v3 (v3 mean 0.900)"); ax[1].legend(fontsize=8, frameon=False, loc="lower right")
    ax[1].grid(axis="x", color=GRID, lw=0.6); ax[1].set_axisbelow(True)
    title(ax[1], "(b) Check 2, extreme scenarios: both fail")
    save(fig, "chart_p3_candidates.png")


# 6.6 BC with video-like observations (evaluations/research_20261110/hvil_observation_ablation_381.md, hvil_target_residual_391.md)
def il_video_bc():
    lab = ["native\nobservations", "goal\nfrom video", "velocity\nfrom video", "joint targets\nfrom video",
           "joint targets\ncorrected", "everything\nfrom video"]
    v = [1.164, 0.883, 1.094, 0.008, 0.133, 0.031]
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    bars(ax, lab, v, fmt="{:.3f}", hl=[0])
    ax.axhline(0.582, color=ORANGE, lw=1.2, ls="--"); ax.text(5.4, 0.61, "cut-off 0.582 (half of native)", ha="right", fontsize=8, color=ORANGE)
    ax.set_ylabel("goals per episode (2 eval seeds)"); ax.set_ylim(0, 1.4)
    save(fig, "chart_il_video_bc.png")


# 7 SO(3) extension
def so3_ext():
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.2))
    bars(ax[0], ["PPO\nseed 1", "PPO\nseed 2", "P2 recipe\nseed 1", "3-expert\nDAgger (8×)"], [5.10, 4.87, 5.32, 5.64], lows=[4.98, 4.75, 4.92, 5.44], hl=[3])
    ax[0].set_ylim(0, 6.8); ax[0].set_ylabel("goals per episode"); title(ax[0], "(a) P2 multi/so3_absolute, worst object")
    ax[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    bars(ax[1], ["RMA", "asym. PPO\nseed 1", "asym. PPO\nseed 2"], [6.90, 7.29, 7.30], lows=[6.08, 7.13, 6.69], hl=[1, 2])
    ax[1].set_ylim(0, 8.8); title(ax[1], "(b) P3 adapt/so3_absolute/ball")
    save(fig, "chart_so3_extension.png")


if __name__ == "__main__":
    for f in (stage1, round2, evolution, throughput, p2_budget, p2_ablation, p2_probe, p3_rma, p3_probe,
              p3_candidates, il_video_bc, so3_ext):
        f()
        print("done", f.__name__)

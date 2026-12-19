"""Figures for report Sections 2.1-2.6 (P1) that are built from episode records.

Reads only official evaluation JSON files inside this repository and writes figures/p1/.
Run from the repository root with any Python that has matplotlib and numpy:
    python scripts/report_figures/p1_figures.py

Each official evaluation file stores one record per episode (goals_reached, dropped, length).
An episode is counted as
  - "dropped"            if dropped is true,
  - "held, no goal"      if it lasted the full 400 control steps (20 s) with 0 goals and no drop,
  - "reached a goal"     otherwise (at least one goal, no drop).
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
EV = ROOT / "evaluations"
OUT = ROOT / "figures" / "p1"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, YELLOW, DEEP = "#2a78d6", "#eda100", "#c43d0f"
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})

S15 = EV / "report_sources_20261115" / "p1"
R10 = EV / "research_20261110"
FIN = EV / "final_acceptance_20261112"
EVAL5 = ["0", "100", "200", "300", "400"]


def stage1_seed0(variant):
    """Seed-0 files of the five yaw-cube training seeds of one Stage-1 variant."""
    first = R10 / f"s1_cube_{variant}.json" if variant in "BC" else S15 / f"s1_cube_{variant}.json"
    return [first] + [S15 / f"s1_cube_{variant}_s{k}.json" for k in range(2, 6)]


ROWS = [
    ("Yaw cube, Stage 1 (seed-0 evaluation)", [
        ("A packaged reward, iteration 100\n(1 training seed, 64 ep.)", [S15 / "s1_cube_A_PARTIAL_iter100.json"]),
        ("A packaged reward, iteration 299\n(5 training seeds, 320 ep.)", stage1_seed0("A")),
        ("B + progress reward, iteration 299\n(5 training seeds, 320 ep.)", stage1_seed0("B")),
        ("C + asymmetric critic, iteration 299\n(5 training seeds, 320 ep.)", stage1_seed0("C")),
    ]),
    ("SO(3) cylinder (evaluation seeds 0-400, 320 ep.)", [
        ("Round 2 control C, 39M samples", [EV / "report_sources_20261114/p1_round2_cylinder/cyl_t1_C.json"]
         + [EV / f"report_sources_20261114/p1_round2_cylinder/cyl_t1_C2_seed{s}.json" for s in EVAL5[1:]]),
        ("Round 2 'all' = cylinder v1, 39M", [R10 / f"cylinder_comparison/all_seed{s}.json" for s in EVAL5]),
        ("cylinder v2, 147M (GPU)", [R10 / f"cyl_long_candidate_seed{s}.json" for s in EVAL5]),
        ("cylinder v3 = v2 + CPU fine-tune", [R10 / f"p1c_cyl_v2_cpuft_seed{s}.json" for s in EVAL5]),
    ]),
    ("Submitted models (reserved seeds 500-900, 320 ep.)", [
        ("ball v3", [FIN / f"p1_ball_seed{s}.json" for s in range(500, 1000, 100)]),
        ("cube v2", [FIN / f"p1_cube_seed{s}.json" for s in range(500, 1000, 100)]),
        ("cylinder v3", [FIN / f"p1_cylinder_seed{s}.json" for s in range(500, 1000, 100)]),
    ]),
]


def outcome_counts(files):
    held = dropped = reached = 0
    for f in files:
        for e in json.loads(f.read_text(encoding="utf-8"))["metrics"]["episodes"]:
            if e["dropped"]:
                dropped += 1
            elif e["goals_reached"] == 0:
                held += 1
            else:
                reached += 1
    return held, dropped, reached


def outcomes():
    labels, data, group_rows = [], [], []
    for group, rows in ROWS:
        group_rows.append((group, len(labels)))
        for name, files in rows:
            labels.append(name)
            data.append(outcome_counts(files))
    data = np.array(data, dtype=float)
    pct = 100 * data / data.sum(axis=1, keepdims=True)

    # leave one empty slot above each group for its heading
    ypos, y = [], 0
    starts = {start for _, start in group_rows}
    heads = []
    for i in range(len(labels)):
        if i in starts:
            heads.append(y)
            y += 1
        ypos.append(y)
        y += 1
    ypos = np.array(ypos)

    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    names = ["held the full 20 s, no goal", "dropped the object", "reached at least one goal, no drop"]
    colors = [YELLOW, DEEP, BLUE]
    left = np.zeros(len(labels))
    for k in range(3):
        ax.barh(ypos, pct[:, k], left=left, height=0.68, color=colors[k], edgecolor="white", linewidth=2,
                label=names[k])
        for i in range(len(labels)):
            if pct[i, k] >= 6:
                ax.text(left[i] + pct[i, k] / 2, ypos[i], f"{pct[i, k]:.0f}%", ha="center", va="center",
                        fontsize=8, color="white" if k else INK)
        left += pct[:, k]
    for (group, _), hy in zip(group_rows, heads):
        ax.text(-1, hy, group, fontsize=9, color=INK, fontweight="bold", va="center", ha="left")
    ax.set_yticks(ypos, labels, fontsize=8)
    ax.set_ylim(y - 0.4, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of evaluated episodes (%)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.09), ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_p1_outcomes.png", dpi=150)
    plt.close(fig)

    lines = ["| Row | Episodes | Held 20 s, no goal | Dropped | Reached a goal, no drop |", "|---|---:|---:|---:|---:|"]
    for name, row in zip(labels, data.astype(int)):
        lines.append(f"| {name.replace(chr(10), ' ')} | {row.sum()} | {row[0]} | {row[1]} | {row[2]} |")
    (S15 / "episode_outcomes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    outcomes()

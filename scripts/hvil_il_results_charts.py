"""Charts for report section 6.7.7 (imitation learning with the human data).

Reads the committed numeric figure inputs. The original official episode JSONs and training logs
are retained separately in ../records/research_plan/results. Draws
  figures/hvil/fig_hvil_il_scores.png         per-seed official scores and learning curves
  figures/hvil/fig_hvil_il_discriminator.png  discriminator loss and bonus for H2 and H2b
Run with any Python that has matplotlib:  python scripts/hvil_il_results_charts.py
"""
import argparse
import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
DATA = REPO / "evaluations" / "research_20261110" / "hvil_il_chart_data.json"
OUT = REPO / "figures" / "hvil"
ARMS = [("ppo", "PPO", 5, "#5c5c5c"), ("h1", "H1 (v2)", 5, "#2a78d6"), ("h1v3", "H1-v3", 5, "#2E8B57"),
        ("h2", "H2", 2, "#d9622b"), ("h2b", "H2b", 2, "#7b4fb3")]
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})


def scores_figure(data, output):
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ppo = data["seed_means"]["ppo"]
    ax[0].axhline(np.mean(ppo), color=MUTED, lw=1, ls="--", zorder=1)
    ax[0].text(3.5, np.mean(ppo) + 0.01, "PPO mean", ha="center", va="bottom", fontsize=8, color=MUTED)
    for i, (arm, label, n, col) in enumerate(ARMS):
        m = data["seed_means"][arm]
        ax[0].scatter(i + np.linspace(-0.12, 0.12, n), m, s=34, color=col, zorder=3)
        ax[0].plot([i - 0.25, i + 0.25], [np.mean(m)] * 2, color=INK, lw=2, zorder=4)
        ax[0].text(i + 0.28, np.mean(m), f"{np.mean(m):.2f}", va="center", fontsize=8.5, color=INK)
    ax[0].set_xticks(range(len(ARMS)), [f"{a[1]}\n{a[2]} seeds" for a in ARMS], fontsize=8.5)
    ax[0].set_xlim(-0.5, len(ARMS) - 0.1)
    ax[0].set_ylabel("goals per episode")
    ax[0].grid(axis="y", color=GRID, lw=0.6)
    ax[0].set_axisbelow(True)
    ax[0].set_title("(a) Official score per training seed; bar = arm mean",
                    loc="left", fontsize=9.5, color=INK)

    its = [50, 100, 200, 300, 374]
    for arm, label, n, col in ARMS[:4]:
        curves = []
        for curve in data["learning_curves"][arm]:
            curves.append(curve)
            ax[1].plot(its, curve, color=col, lw=0.6, alpha=0.35)
        ax[1].plot(its, np.mean(curves, 0), color=col, lw=2, marker="o", ms=4, label=f"{label} ({n} seeds)")
    ax[1].set_xlabel("training iteration (checkpoint)")
    ax[1].set_ylabel("goals per episode, eval seed 0")
    ax[1].grid(color=GRID, lw=0.6)
    ax[1].set_axisbelow(True)
    ax[1].legend(fontsize=8, frameon=False, loc="lower right")
    ax[1].set_title("(b) Learning curves (exploratory, eval seed 0)",
                    loc="left", fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(output / "fig_hvil_il_scores.png", dpi=150)
    plt.close(fig)


def discriminator_figure(runs, output):
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.5))
    for arm, label, col in (("h2", "H2", "#d9622b"), ("h2b", "H2b", "#7b4fb3")):
        for s, ls in ((1, "-"), (2, ":")):
            rows = runs[f"p1g_il_{arm}_s{s}"]
            it = [r["iteration"] for r in rows]
            ax[0].plot(it, [r["motion_loss"] for r in rows], color=col, ls=ls, lw=1.3, label=f"{label} seed {s}")
            ax[1].plot(it, [max(r["motion_bonus"], 1e-5) for r in rows], color=col, ls=ls, lw=1.3,
                       label=f"{label} seed {s}")
    ax[0].axhline(np.log(2), color=MUTED, lw=0.8, ls="--")
    ax[0].text(370, np.log(2), "chance (ln 2)", ha="right", va="bottom", fontsize=8, color=MUTED)
    ax[0].axhline(0.05, color=INK, lw=0.9, ls="--")
    ax[0].text(370, 0.05, "registered gate 0.05", ha="right", va="bottom", fontsize=8, color=INK)
    ax[0].axvline(50, color=GRID, lw=1)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("discriminator loss")
    ax[0].set_title("(a) Discriminator loss; the gate uses the mean after iteration 50",
                    loc="left", fontsize=9.5, color=INK)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("mean style bonus per step (log)")
    ax[1].set_title("(b) Bonus added to the reward (logged to 4 decimals)", loc="left", fontsize=9.5, color=INK)
    for a in ax:
        a.set_xlabel("training iteration")
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
    ax[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(output / "fig_hvil_il_discriminator.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=pathlib.Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA.read_bytes())
    scores_figure(data, args.output_dir)
    discriminator_figure(data["motion_diagnostics"], args.output_dir)

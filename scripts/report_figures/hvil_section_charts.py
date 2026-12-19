"""Charts for report Section 6.7 (human-video demonstrations) that are built from files in the repo.

Inputs:  evaluations/report_sources_20261115/hvil/  (unchanged copies of the CV records, manifests,
         and derived_counts.json written by extract_hvil_counts.py from the local workspace)
Outputs: figures/hvil/fig_hvil_sync_check.png, fig_hvil_camera_check.png, fig_hvil_tracking.png,
         fig_hvil_funnel.png, fig_hvil_per_take.png, fig_hvil_overlap.png, fig_hvil_replay_v2_v3.png

Usage (from the repo root, any Python with NumPy and Matplotlib):
    python scripts/report_figures/hvil_section_charts.py [--out figures/hvil]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "evaluations" / "report_sources_20261115" / "hvil"
# Same palette as scripts/hvil_cv/report_figures.py; v3 adds the violet slot of the reference palette.
C_V1, C_V2, C_V3, C_CACHE = "#C2410C", "#0072B2", "#6250d6", "#2E8B57"
INK, MUTED, GRID, LIGHT = "#1f1f1f", "#5c5c5c", "#e6e6e6", "#c9c8c3"
CAM_COL = {"cam1": INK, "cam2": C_V2, "cam3": C_V1}
CAM_LABEL = {"cam1": "main (cam1)", "cam2": "right-front (cam2)", "cam3": "left-front (cam3)"}
MOTION = {"A1": "turn CCW, normal", "A2": "turn CW, normal", "A3": "turn CCW, slow", "A4": "turn CW, slow",
          "A5": "half turns back and forth", "B1": "horizontal targets", "B2": "any-direction targets",
          "D1": "roll forward", "D2": "roll back", "D3": "roll to thumb", "D4": "roll to little finger",
          "E1": "fingertip-edge rescue", "E2": "side-edge rescue", "E3": "rescue while turning",
          "E4": "recover from a poke", "F1": "real drops"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
                     "savefig.dpi": 150})


def load(name):
    return json.loads((SRC / name).read_text(encoding="utf-8"))


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / name)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=10, color=INK)


# ------------------------------------------------------------------ 1. time synchronisation
def fig_sync(out):
    sync = load("work/sync.json")
    closure = [(t["take_id"], abs(t["closure_ms"])) for t in sync["takes"] if t.get("closure_ms") not in (None, 0)]
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
    v = np.array([c for _, c in closure])
    y = np.random.default_rng(0).uniform(-0.25, 0.25, len(v))
    for (tid, c), yi in zip(closure, y):
        if c > 40:
            ax[0].annotate(f"{tid}: {c / 1000:.1f} s\n(no tap in cam2)", (38, yi), xytext=(2.5, 0.33), fontsize=8,
                           color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax[0].scatter(np.clip(v, 0.01, 38), y, s=22, color=C_V2, alpha=0.75, edgecolor="white", lw=0.6, zorder=3)
    ax[0].axvline(16.7, color=C_V1, lw=1.2, ls="--")
    ax[0].text(15.5, -0.3, "one frame\n(16.7 ms)", ha="right", va="top", fontsize=8.5, color=C_V1)
    med = np.median(v)
    ax[0].axvline(med, color=INK, lw=1)
    ax[0].text(med * 1.15, -0.42, f"median {med:.2f} ms", fontsize=8.5, color=INK, va="bottom")
    ax[0].set_xscale("log")
    ax[0].set_xlim(0.008, 45)
    ax[0].set_ylim(-0.5, 0.5)
    ax[0].set_yticks([])
    ax[0].spines["left"].set_visible(False)
    ax[0].set_xlabel("loop error of the three pairwise offsets, ms (log scale)")
    title(ax[0], f"(a) Three-phone loop check, {len(v)} clips")
    ax[0].grid(axis="x", color=GRID, lw=0.6)
    for cam, col in (("cam2", C_V2), ("cam3", C_V1)):
        for kind, ls, lab in (("_nominal", "--", "frame number × 59.94"), ("", "-", "per-frame timestamps")):
            rows = load(f"work/sync_window_check_01_C0a_1{kind}.json")[cam]
            t = [r["t0_s"] + 5 for r in rows if r["n"] >= 5]
            s = [r["best_shift_frames"] for r in rows if r["n"] >= 5]
            ax[1].plot(t, s, ls=ls, color=col, lw=1.8, marker="o", ms=3.5,
                       label=f"{CAM_LABEL[cam]}, {lab}")
    ax[1].axhspan(-0.5, 0.5, color=GRID, zorder=0)
    ax[1].axhline(0, color=MUTED, lw=0.8)
    ax[1].set_xlabel("time in the start checkerboard clip (s)")
    ax[1].set_ylabel("best frame shift (frames)")
    title(ax[1], "(b) Frame shift that best triangulates the moving board")
    ax[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    ax[1].grid(color=GRID, lw=0.6)
    save(fig, out, "fig_hvil_sync_check.png")


# ------------------------------------------------------------------ 2. camera poses per clip
def fig_camera(out):
    epi = load("work/epi_scan_start.json")
    ball = {r["take"]: r for r in load("work/ball3d_report.json")}
    order = [k for k in epi if k in ball]
    x = np.arange(len(order))
    fig, ax = plt.subplots(2, 1, figsize=(10.4, 5.6), sharex=True)
    e = np.array([epi[k]["cam1-cam2"]["median_px"] or np.nan for k in order])
    ax[0].bar(x, e, color=[C_V1 if v > 20 else LIGHT for v in e], width=0.75)
    title(ax[0], "(a) One checkerboard calibration for the whole session: main/right-front epipolar error of the ball centre")
    ax[0].set_ylabel("median, px")
    ax[0].grid(axis="y", color=GRID, lw=0.6)
    for cam in ("cam1", "cam2", "cam3"):
        ax[1].plot(x, [ball[k]["reproj_median_px"][cam] for k in order], "o-", ms=3.5, lw=1.2,
                   color=CAM_COL[cam], label=CAM_LABEL[cam])
    bad = order.index("09_A3_2")
    ax[1].annotate("09_A3_2: no tap in cam2 audio,\nexcluded", (bad, 9.1), xytext=(bad + 3, 7.6), fontsize=8.5,
                   color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    title(ax[1], "(b) Camera poses re-estimated per clip from the ball: ball reprojection error")
    ax[1].set_ylabel("median, px")
    ax[1].set_ylim(0, 10)
    ax[1].legend(fontsize=8, ncol=3, loc="upper right")
    ax[1].grid(axis="y", color=GRID, lw=0.6)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(order, rotation=90, fontsize=7)
    ax[1].set_xlabel("clip, in recording order")
    save(fig, out, "fig_hvil_camera_check.png")


# ------------------------------------------------------------------ 3. ball and hand detection
def fig_tracking(out):
    d = load("derived_counts.json")["left_front_tracker"]
    rows = sorted((r for r in d["per_clip"] if r["code"] not in ("C0a", "C3")), key=lambda r: r["take"])  # no ball in C0a, C3
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        ax[0].plot([100 * r["first_on_ball"], 100 * r["final_detected"]], [yi, yi], color=LIGHT, lw=2, zorder=1)
    ax[0].scatter([100 * r["first_on_ball"] for r in rows], y, s=30, color=C_V1, zorder=3,
                  label="first tracker: circle on the ball")
    ax[0].scatter([100 * r["final_detected"] for r in rows], y, s=30, color=C_V2, zorder=3,
                  label="final tracker: ball found")
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([r["take"] for r in rows], fontsize=7.5)
    ax[0].set_xlim(-3, 103)
    ax[0].set_xlabel("frames of the left-front clip (%)")
    title(ax[0], f"(a) Left-front ball tracking, {len(rows)} clips with a ball")
    ax[0].legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.04), ncol=2)
    ax[0].grid(axis="x", color=GRID, lw=0.6)
    md = (SRC / "work/hands2d_detection_report.md").read_text(encoding="utf-8")
    table = {}
    for line in md.splitlines():
        m = re.match(r"\|\s*([A-F]\d)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%\s*\|", line)
        if m:
            table[m.group(1)] = [float(m.group(k)) for k in (2, 3, 4)]
    codes = [c for c in MOTION if c in table]
    yy = np.arange(len(codes))[::-1]
    for k, cam in enumerate(("cam1", "cam2", "cam3")):
        ax[1].scatter([table[c][k] for c in codes], yy, s=30, color=CAM_COL[cam], label=CAM_LABEL[cam], zorder=3,
                      marker="os^"[k])
    ax[1].set_yticks(yy)
    ax[1].set_yticklabels([f"{c}  {MOTION[c]}" for c in codes], fontsize=7.5)
    ax[1].set_xlim(-3, 103)
    ax[1].set_xlabel("frames where MediaPipe found the hand (%)")
    title(ax[1], "(b) Hand landmarks by view and motion")
    ax[1].legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.04), ncol=3)
    ax[1].grid(axis="x", color=GRID, lw=0.6)
    save(fig, out, "fig_hvil_tracking.png")


# ------------------------------------------------------------------ 4. data through the pipeline
def replay_by_take(manifest):
    m = load(f"manifests/{manifest}")
    return {t["name"].replace(".npz", ""): t["replay"] for t in m["takes"]}, m


def fig_funnel(out):
    d = load("derived_counts.json")["rows_total"]
    m1 = load("manifests/h1_h2_399_prepared_manifest.json")["replay"]
    m2 = load("manifests/h1_h2_404_prepared_manifest.json")["replay"]
    m3 = load("manifests/h1v3b_prepared_manifest.json")["replay"]
    kept3 = load("manifests/h1v3b_le3mm_manifest.json")["kept"]
    stages = ["rows on the 15 Hz grid", "valid rows", "start-state candidates", "pass the physics check",
              "used as H1 start states"]
    vals = {"v1": [d["rows"], d["valid_v1"], m1["candidates"], m1["passed"], 0],
            "v2": [d["rows"], d["valid_v2"], m2["candidates"], m2["passed"], m2["passed"]],
            "v3": [d["rows"], d["valid_v3b"], m3["candidates"], m3["passed"], kept3]}
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    y = np.arange(len(stages))[::-1]
    h = 0.26
    for k, (tag, col) in enumerate((("v1", C_V1), ("v2", C_V2), ("v3", C_V3))):
        b = ax.barh(y + (1 - k) * h, vals[tag], h * 0.92, color=col, label=f"retargeting {tag}")
        for bi, v in zip(b, vals[tag]):
            ax.text(bi.get_width() + 250, bi.get_y() + bi.get_height() / 2, f"{v:,}", va="center", fontsize=7.5,
                    color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(stages)
    ax.set_xlim(0, 28500)
    ax.set_xlabel("count")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.6)
    title(ax, "From 42 motion clips to start states (v3 keeps passing states with ≤ 3 mm overlap)")
    save(fig, out, "fig_hvil_funnel.png")


def fig_per_take(out):
    rows = load("derived_counts.json")["rows_per_take"]
    r3, _ = replay_by_take("h1v3b_prepared_manifest.json")
    names = sorted(rows)
    y = np.arange(len(names))[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 8.4), sharey=True, gridspec_kw={"width_ratios": [1.4, 1]})
    ax[0].barh(y, [rows[n]["rows"] for n in names], 0.75, color=LIGHT, label="rows (15 Hz)")
    ax[0].barh(y, [rows[n]["valid_v3b"] for n in names], 0.75, color=C_V3, label="valid rows, v3")
    for yi, n in zip(y, names):
        ax[0].text(rows[n]["rows"] + 8, yi, f"{100 * rows[n]['valid_v3b'] / rows[n]['rows']:.0f}%", va="center",
                   fontsize=7, color=MUTED)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(names, fontsize=7.5)
    ax[0].set_xlabel("rows per clip")
    ax[0].legend(fontsize=8, loc="lower right")
    ax[0].grid(axis="x", color=GRID, lw=0.6)
    title(ax[0], "(a) Valid rows per clip")
    ax[1].barh(y, [r3[n]["candidates"] for n in names], 0.75, color=LIGHT, label="candidates")
    ax[1].barh(y, [r3[n]["passed"] for n in names], 0.75, color=C_V3, label="passed, v3")
    ax[1].set_xlabel("start states per clip")
    ax[1].legend(fontsize=8, loc="lower right")
    ax[1].grid(axis="x", color=GRID, lw=0.6)
    title(ax[1], "(b) Physics check per clip")
    save(fig, out, "fig_hvil_per_take.png")


# ------------------------------------------------------------------ 5. fingertip overlap
def fig_overlap(out):
    ov = load("derived_counts.json")["fk_overlap"]
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    groups = (("official_cache", "official grasp cache", C_CACHE), ("v2", "retargeting v2", C_V2),
              ("v3b", "retargeting v3", C_V3))
    for key, lab, col in groups:
        g = ov[key]
        bins = np.array(g["hist_bins_mm"])
        cum = np.concatenate([[0], np.cumsum(g["hist_counts"])]) / g["n"] * 100
        ax[0].step(bins, cum, where="post", color=col, lw=2,
                   label=f"{lab}: median {g['deepest_overlap_mm_p5_25_50_75_95'][2]:.1f} mm, "
                         f"> 3 mm in {100 * g['frac_deepest_overlap_gt_3mm']:.1f}%")
    ax[0].axvline(3, color=INK, lw=1, ls="--")
    ax[0].text(3.3, 4, "3 mm", fontsize=8.5, color=INK)
    ax[0].set_xlim(0, 25)
    ax[0].set_ylim(0, 102)
    ax[0].set_xlabel("deepest fingertip overlap into the ball in a frame (mm)")
    ax[0].set_ylabel("frames with at most this overlap (%)")
    ax[0].legend(fontsize=8, loc="center right", bbox_to_anchor=(1, 0.45))
    ax[0].grid(color=GRID, lw=0.6)
    title(ax[0], "(a) How far the fingertips sit inside the ball (cumulative)")
    fingers = ["index", "middle", "ring", "thumb"]
    y = np.arange(4)[::-1]
    for k, (key, lab, col) in enumerate(groups):
        ax[1].scatter(ov[key]["gap_mm_median_ff_mf_rf_th"], y + (1 - k) * 0.18, s=40, color=col, label=lab, zorder=3)
    ax[1].axvline(0, color=INK, lw=1)
    ax[1].text(0.3, -0.55, "touching", fontsize=8, color=INK)
    ax[1].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2)
    ax[1].set_yticks(y)
    ax[1].set_yticklabels(fingers)
    ax[1].set_xlabel("median gap to the ball surface (mm; < 0 = inside)")
    ax[1].grid(axis="x", color=GRID, lw=0.6)
    title(ax[1], "(b) Per fingertip")
    save(fig, out, "fig_hvil_overlap.png")


# ------------------------------------------------------------------ 6. physics check by motion, v2 vs v3
def fig_replay(out):
    agg = {}
    for tag, man in (("v2", "h1_h2_404_prepared_manifest.json"), ("v3", "h1v3b_prepared_manifest.json")):
        r, m = replay_by_take(man)
        acc = defaultdict(lambda: [0, 0])
        for name, rep in r.items():
            code = name.split("_")[1]
            acc[code][0] += rep["passed"]
            acc[code][1] += rep["candidates"]
        agg[tag] = (acc, m["replay"]["passed"] / m["replay"]["candidates"])
    codes = list(MOTION)
    y = np.arange(len(codes))[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for k, (tag, col) in enumerate((("v2", C_V2), ("v3", C_V3))):
        acc, overall = agg[tag]
        rate = [100 * acc[c][0] / acc[c][1] for c in codes]
        ax.barh(y + (0.5 - k) * 0.38, rate, 0.36, color=col, label=f"{tag}: {100 * overall:.1f}% overall")
        for yi, rr in zip(y, rate):
            ax.text(rr + 0.8, yi + (0.5 - k) * 0.38, f"{rr:.0f}%", va="center", fontsize=7, color=INK)
    ax.axvline(10, color=C_V1, lw=1.2, ls="--")
    ax.text(11, len(codes) - 0.45, "registered floor: 10%", color=C_V1, fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c}  {MOTION[c]}" for c in codes], fontsize=8.5)
    ax.set_xlim(0, 108)
    ax.set_xlabel("start states that survive 3 control steps in the official CPU physics (%)")
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0, -0.09), ncol=2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    save(fig, out, "fig_hvil_replay_v2_v3.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(REPO / "figures" / "hvil"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig_sync, fig_camera, fig_tracking, fig_funnel, fig_per_take, fig_overlap, fig_replay):
        f(out)


if __name__ == "__main__":
    main()

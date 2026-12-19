"""Derive the counts behind the new Section 6.7 charts from the local human-video workspace.

Reads HW2/human_video_il (raw footage, CV outputs, retargeted takes; kept outside the repo) and
the official grasp cache in the repo. Writes:
  github_repo/evaluations/report_sources_20261115/hvil/derived_counts.json
  github_repo/figures/hvil/fig_hvil_prep.jpg       (two cropped stills, no faces)
Run with the CV environment (NumPy, Pillow, Matplotlib; FFmpeg on PATH or FFMPEG env var):
  python -I extract_hvil_counts.py
"""
import glob
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

# The repository checkout lives inside the local HW2 workspace (HW2/github_repo); HW2_ROOT overrides it.
REPO = Path(__file__).resolve().parents[3]
HW2 = Path(os.environ.get("HW2_ROOT", REPO.parent))
HV = HW2 / "human_video_il"
W = HV / "work"
OUT = REPO / "evaluations" / "report_sources_20261115" / "hvil"
FIG = REPO / "figures" / "hvil"
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
sys.path.insert(0, str(REPO / "scripts" / "hvil_cv"))
from allegro_fk import FINGERS, AllegroFK  # noqa: E402

TIP_HALF = np.array([0.010, 0.010, 0.010, 0.008])   # fingertip capsule half-lengths, MJCF
R_TIP, R_BALL = 0.012, 0.040                          # capsule radius, simulated ball radius (m)
fk = AllegroFK()


def surface_gaps(q, ball):
    """Gap between each fingertip capsule and the ball surface (m); negative = overlap."""
    out = np.empty((len(q), 4))
    for i, f in enumerate(FINGERS):
        tip, _, _, R, _ = fk.finger(f, q[:, 4 * i:4 * i + 4], with_frames=True)
        ax = R[..., :, 2]
        s = np.clip(np.einsum("ni,ni->n", ball - tip, ax), -TIP_HALF[i], TIP_HALF[i])
        out[:, i] = np.linalg.norm(tip + s[:, None] * ax - ball, axis=1) - R_TIP - R_BALL
    return out


def overlap_summary(g):
    deep = np.maximum(0.0, -g.min(1)) * 1000.0
    bins = np.arange(0, 25.25, 0.25)
    hist, _ = np.histogram(np.clip(deep, 0, 24.99), bins)
    return {"n": int(len(g)),
            "deepest_overlap_mm_p5_25_50_75_95": [round(float(v), 2) for v in np.percentile(deep, [5, 25, 50, 75, 95])],
            "frac_deepest_overlap_gt_3mm": round(float((deep > 3).mean()), 4),
            "gap_mm_median_ff_mf_rf_th": [round(float(v), 2) for v in np.median(g, 0) * 1000],
            "hist_bins_mm": [round(float(b), 2) for b in bins], "hist_counts": hist.tolist()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"note": "Derived by extract_hvil_counts.py from the local human_video_il workspace; see README.md."}
    takes = json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]

    # 1. recording: clips, durations, frames
    per_code = defaultdict(lambda: {"clips": 0, "cam1_seconds": 0.0})
    frames = defaultdict(int)
    seconds = defaultdict(float)
    for t in takes:
        per_code[t["code"]]["clips"] += 1
        per_code[t["code"]]["cam1_seconds"] = round(per_code[t["code"]]["cam1_seconds"] + t["cams"]["cam1"]["duration_s"], 2)
        for c, m in t["cams"].items():
            frames[c] += m["nb_frames"]
            seconds[c] += m["duration_s"]
    motion = [t["cams"]["cam1"]["duration_s"] for t in takes if t["code"][0] in "ABDEF"]
    res["recording"] = {"clips_per_phone": len(takes), "frames_per_phone": dict(frames),
                        "minutes_per_phone": {c: round(s / 60, 1) for c, s in seconds.items()},
                        "motion_clips": len(motion), "motion_minutes_cam1": round(sum(motion) / 60, 1),
                        "motion_clip_seconds_median_min_max": [round(float(np.median(motion)), 1), round(min(motion), 1), round(max(motion), 1)],
                        "first_last_cam1_start": [min(t["cams"]["cam1"]["creationdate"] for t in takes),
                                                  max(t["cams"]["cam1"]["creationdate"] for t in takes)],
                        "per_code": dict(sorted(per_code.items()))}

    # 2. rows and valid rows per take and retargeting version (15 Hz grid)
    per_take = {}
    for tag, folder in (("v1", "takes"), ("v2", "takes_v2"), ("v3b", "takes_v3b")):
        for f in sorted(glob.glob(str(HV / folder / "*.npz"))):
            d = np.load(f)
            row = per_take.setdefault(Path(f).stem, {"rows": int(len(d["valid"]))})
            row[f"valid_{tag}"] = int(d["valid"].sum())
    res["rows_per_take"] = per_take
    res["rows_total"] = {k: int(sum(r[k] for r in per_take.values())) for k in ("rows", "valid_v1", "valid_v2", "valid_v3b")}

    # 3. fingertip-ball overlap from forward kinematics: official cache, v2 and v3b valid frames
    cache = np.load(REPO / "src/hw2_dexhand/assets/caches/allegro_ball_grasp_10k.npy").astype(float)
    w = cache[:, 16:19]
    palm = np.stack([w[:, 2], -w[:, 0], -w[:, 1]], 1)   # world = (-y, -z, x) of palm
    groups = {"official_cache": surface_gaps(cache[:, :16], palm)}
    for tag, folder in (("v2", "takes_v2"), ("v3b", "takes_v3b")):
        G = []
        for f in sorted(glob.glob(str(HV / folder / "*.npz"))):
            d = np.load(f)
            v = d["valid"].astype(bool)
            G.append(surface_gaps(d["q"][v], d["ball_pos"][v]))
        groups[tag] = np.concatenate(G)
    res["fk_overlap"] = {k: overlap_summary(g) for k, g in groups.items()}

    # 4. left-front ball tracker: first version (partial backup) vs final
    n2t = {t["cams"]["cam3"]["name"].replace(".MOV", ""): (f'{t["folder"][:2]}_{t["code"]}_{t["index"]}', t["code"]) for t in takes}
    rows = []
    for sub in ("cam3", "cam3_late"):
        for f in sorted(glob.glob(str(W / "ball2d_v1_backup" / sub / "*.npz"))):
            stem = Path(f).stem
            a, b = np.load(f), np.load(W / "ball2d" / "cam3" / f"{stem}.npz")
            n = min(len(a["cx"]), len(b["cx"]))
            dist = np.hypot(a["cx"][:n] - b["cx"][:n], a["cy"][:n] - b["cy"][:n])
            rows.append({"clip": stem, "take": n2t[stem][0], "code": n2t[stem][1],
                         "first_detected": round(float(np.isfinite(a["cx"][:n]).mean()), 4),
                         "first_on_ball": round(float((dist < 0.5 * b["r"][:n]).mean()), 4),
                         "final_detected": round(float(np.isfinite(b["cx"][:n]).mean()), 4), "frames": int(n)})
    final_motion = [np.isfinite(np.load(f)["cx"]) for f in glob.glob(str(W / "ball2d" / "cam3" / "*.npz"))
                    if n2t.get(Path(f).stem, ("", "C"))[1][0] in "ABDEF"]
    res["left_front_tracker"] = {
        "definition": "first_on_ball: first tracker's circle centre within half the final radius of the final tracker's centre",
        "clips_with_first_tracker_output": len(rows), "per_clip": rows,
        "final_detected_all_43_motion_clips": round(float(np.concatenate(final_motion).mean()), 4)}

    (OUT / "derived_counts.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows_per_take",)}, ensure_ascii=False)[:3000])
    prep_figure()


def grab(file, t):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "f.png"
        subprocess.run([FFMPEG, "-v", "error", "-ss", str(t), "-i", str(file), "-frames:v", "1", str(p)], check=True)
        from PIL import Image
        return np.asarray(Image.open(p).convert("RGB"))


def prep_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    cjk = font_manager.FontProperties(fname=r"C:\Windows\Fonts\msjh.ttc")
    raw = HV / "raw"
    c3 = grab(next((raw / "cam3").glob("05_C3_*/IMG_0331.MOV")), 17)[0:860, 380:1700]
    c4 = grab(next((raw / "cam1").glob("06_C4_*/IMG_8803.MOV")), 8)[120:1080, 600:1320]
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.6), gridspec_kw={"width_ratios": [1320 / 860, 720 / 960]})
    ax[0].imshow(c3)
    ax[1].imshow(c4)
    ink = "#1f1f1f"
    box = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)
    arrow = dict(arrowstyle="-|>", color="white", lw=1.6)
    for xy, txt, xyt in (((452, 398), "two thumb dots (nail, knuckle)", (40, 560)), ((547, 433), "", (420, 538)),
                         ((766, 492), "wrist-crease dot", (760, 700)),
                         ((910, 372), "forearm dot", (1010, 250)), ((620, 160), "yellow chair", (120, 80))):
        ax[0].annotate(txt, xy, xytext=xyt, color=ink, fontsize=9, bbox=box if txt else None, arrowprops=arrow)
    ax[0].set_title("(a) Left-front phone, empty-hand clip C3", loc="left", fontsize=10, pad=6)
    ax[1].annotate("「一」 on top", (250, 250), xytext=(300, 60), color=ink, fontsize=9, bbox=box, arrowprops=arrow, fontproperties=cjk)
    ax[1].annotate("「十」 faces the\nmain phone", (270, 440), xytext=(400, 640), color=ink, fontsize=9, bbox=box, arrowprops=arrow,
                   fontproperties=cjk)
    ax[1].set_title("(b) Main phone, reference clip C4", loc="left", fontsize=10, pad=6)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_hvil_prep.jpg", dpi=110, pil_kwargs={"quality": 82})
    print("wrote", FIG / "fig_hvil_prep.jpg")


if __name__ == "__main__":
    if sys.argv[1:] == ["--prep-only"]:
        prep_figure()
    else:
        main()

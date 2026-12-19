"""Check MediaPipe fingertips against the red nail dots.

For every frame with a plausible hand (after the label/tap seconds), each of the thumb, index,
middle and ring fingertip landmarks (4, 8, 12, 16) is paired with its nearest red dot. A pair
counts as a match when the dot lies within 0.6 ball radii (~2.1 cm) of the landmark. Distances are
converted to centimetres with the ball radius as the scale (tennis ball radius 3.5 cm), which is
exact only at the ball's depth, so treat the numbers as approximate.

The MediaPipe tip landmark sits at the end of the finger, while the sticker is on the middle of
the nail, so a ~0.5-1 cm offset is expected even for a perfect landmark.

Output: work/hands2d/fingertip_vs_dots.json and a table on stdout.
"""
import json
import pathlib

import numpy as np

from hands2d import SKIP_S, WORK, load_takes, take_code

TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16}
BALL_R_CM = 3.5
MATCH_R = 0.6


def clip_stats(z, skip):
    t, ok = z["t"], z["plausible"]
    act = (t >= t[0] + skip) & ok & np.isfinite(z["ball_r"])
    if not act.any():
        return None
    kp, dots, br = z["kp"][act], z["dots"][act], z["ball_r"][act]
    out = {}
    for name, j in TIPS.items():
        d = np.hypot(dots[:, :, 0] - kp[:, j, None, 0], dots[:, :, 1] - kp[:, j, None, 1])
        d = np.where(np.isfinite(d), d, np.inf).min(1) / br
        m = d < MATCH_R
        out[name] = dict(frames=int(act.sum()), match=int(m.sum()),
                         dist_cm=(d[m] * BALL_R_CM).tolist())
    return out


def main():
    takes = load_takes()
    agg = {}
    for p in sorted((WORK / "hands2d").glob("cam*/*.npz")):
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        if take_code(meta["take"]) in ("C0a", "C0b", "C1", "C2", "C3"):
            continue
        skip = SKIP_S
        if isinstance(takes, dict) and isinstance(takes.get(p.stem), dict):
            skip = float(takes[p.stem].get("start_s", skip))
        s = clip_stats(z, skip)
        if s is None:
            continue
        for name, v in s.items():
            a = agg.setdefault(meta["cam"], {}).setdefault(name, dict(frames=0, match=0, d=[]))
            a["frames"] += v["frames"]
            a["match"] += v["match"]
            a["d"] += v["dist_cm"]
    rep = {}
    lines = ["| camera | finger | frames with plausible hand | nail dot within 2.1 cm | median dist cm | p90 cm |",
             "|---|---|---:|---:|---:|---:|"]
    for cam in sorted(agg):
        for name in TIPS:
            a = agg[cam][name]
            d = np.array(a["d"])
            med = float(np.median(d)) if d.size else np.nan
            p90 = float(np.percentile(d, 90)) if d.size else np.nan
            rep[f"{cam}/{name}"] = dict(frames=a["frames"], match_rate=a["match"] / max(a["frames"], 1),
                                        median_cm=med, p90_cm=p90)
            lines.append(f"| {cam} | {name} | {a['frames']} | {a['match'] / max(a['frames'], 1):.1%} | {med:.2f} | {p90:.2f} |")
    (WORK / "hands2d" / "fingertip_vs_dots.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    (WORK / "hands2d" / "fingertip_vs_dots.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

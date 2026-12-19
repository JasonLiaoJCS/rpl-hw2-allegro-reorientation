"""Scan all takes: cam1-cam2 (and other pairs when available) epipolar distance of the ball
centre under a given calibration. A step change across takes means a phone moved.
Usage: python epi_scan.py WORK [--calib-key start] [--min-score 0.4]"""
import argparse, json, pathlib, sys
import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import ball_tri
from timebase import TakeClock

CAMS = ("cam1", "cam2", "cam3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--calib-key", default="start")
    ap.add_argument("--min-score", type=float, default=0.4)
    a = ap.parse_args()
    ball_tri.MIN_SCORE = a.min_score
    W = pathlib.Path(a.work)
    sfx = "" if a.calib_key == "start" else "_end"
    cal = {}
    for c in CAMS:
        j = json.loads((W / f"calib_{c}.json").read_text(encoding="utf-8"))
        R, t = np.array(j["R" + sfx]), np.array(j["t" + sfx])
        cal[c] = {"K": np.array(j["K" + sfx]), "dist": np.array(j["dist" + sfx]), "P": np.c_[R, t], "rvec": cv2.Rodrigues(R)[0], "t": t}
    takes = json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]
    res = {}
    for tk in takes:
        Z = {}
        for c in CAMS:
            p = W / "ball2d" / c / (pathlib.Path(tk["cams"][c]["name"]).stem + ".npz")
            if p.exists():
                z = np.load(p)
                Z[c] = {k: z[k] for k in ("cx", "cy", "r", "score")}
        if "cam1" not in Z or "cam2" not in Z:
            continue
        clock = TakeClock(W, tk["take_id"])
        f1 = np.arange(len(Z["cam1"]["cx"]))
        fmap = {"cam1": f1.astype(float), **{c: clock.map_frame(c, f1) for c in ("cam2", "cam3")}}
        if "cam3" not in Z:
            Z["cam3"] = {k: np.full(1, np.nan) for k in ("cx", "cy", "r", "score")}
            fmap["cam3"] = np.full(len(f1), np.nan)
        e = ball_tri.epipolar(Z, cal, fmap)
        res[tk["take_id"]] = e
        print(f"{tk['take_id']:<12} " + "  ".join(f"{k}: {v['median_px']:7.1f}px (n={v['n']:4d})" if v["median_px"] is not None else f"{k}:     n/a" for k, v in e.items()), flush=True)
    (W / f"epi_scan_{a.calib_key}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

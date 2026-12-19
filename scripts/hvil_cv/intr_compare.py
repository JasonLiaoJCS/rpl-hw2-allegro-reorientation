"""Compare intrinsic models per camera with held-out views (fit on one half of the selected
views, PnP + reprojection on the other half), for start, end and pooled sessions.
Usage: python intr_compare.py BOARD_DIR [--out json]"""
import argparse, json, pathlib, sys
import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from calib_rig import load, motion_at
from calib_intrinsics import spread_select
from detect_board import board_points

SIZE = (1920, 1080)
MODELS = {
    "full5": 0,
    "f_pp_k1k2": cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3,
    "f_k1k2_ppcentre": cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_PRINCIPAL_POINT,
    "f_k1_ppcentre": cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_K2,
}


def views(ds, k=80):
    found = []
    for d in ds:
        for i, f in enumerate(d["frame"]):
            if motion_at(d, int(f)) < 3.0:
                found.append({"frame": int(f), "corners": d["corners"][i].reshape(-1, 1, 2).astype(np.float32), "sharp": d["sharp"][i]})
    return spread_select(found, k)


def fit_eval(sel, flags):
    objp = board_points()
    tr, te = sel[0::2], sel[1::2]
    K0 = np.array([[1500.0, 0, SIZE[0] / 2], [0, 1500.0, SIZE[1] / 2], [0, 0, 1]])
    use_guess = cv2.CALIB_USE_INTRINSIC_GUESS if flags & cv2.CALIB_FIX_PRINCIPAL_POINT else 0
    rms, K, dist, _, _ = cv2.calibrateCamera([objp] * len(tr), [v["corners"] for v in tr], SIZE, K0.copy(), None, flags=flags | use_guess)
    e = []
    for v in te:
        ok, r, t = cv2.solvePnP(objp, v["corners"], K, dist)
        p = cv2.projectPoints(objp, r, t, K, dist)[0]
        e.append(np.sum((p - v["corners"]) ** 2, axis=2).ravel())
    e = np.concatenate(e)
    return {"fit_rms": float(rms), "heldout_rms": float(np.sqrt(e.mean())), "f": float(K[0, 0]), "fy": float(K[1, 1]),
            "cx": float(K[0, 2]), "cy": float(K[1, 2]), "k1": float(dist.ravel()[0]), "k2": float(dist.ravel()[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("board_dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = {}
    for c in ("cam1", "cam2", "cam3"):
        sess = {"start": [load(a.board_dir, c, "start")], "end": [load(a.board_dir, c, "end")]}
        sess["pooled"] = sess["start"] + sess["end"]
        for s, ds in sess.items():
            sel = views(ds)
            for m, fl in MODELS.items():
                r = fit_eval(sel, fl)
                res[f"{c}/{s}/{m}"] = r
                print(f"{c} {s:<6} {m:<16} fit {r['fit_rms']:.3f} heldout {r['heldout_rms']:.3f}  f {r['f']:.0f}/{r['fy']:.0f} "
                      f"pp ({r['cx']:.0f},{r['cy']:.0f}) k1 {r['k1']:+.3f} k2 {r['k2']:+.3f}", flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

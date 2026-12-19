"""Per take: how large a small rotation of cam2 (about its own centre, relative to the C0a
calibration) is needed to bring the cam1-cam2 ball epipolar error back to the C0a level.
Only diagnoses the per-take drift found by epi_scan.py; one camera pair observes ~2 of the
3 rotation components, and a principal-point shift (OIS / stabilisation crop) looks the same.
Usage: python epi_fix_scan.py WORK [--calib-key start] [--min-score 0.4]"""
import argparse, json, pathlib, sys
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import ball_tri
from timebase import TakeClock


def pairs(Z, fmap, a, b, n1):
    A, B = [], []
    for f in range(n1):
        va = ball_tri.interp_track(Z[a], fmap[a][f]) if np.isfinite(fmap[a][f]) else None
        vb = ball_tri.interp_track(Z[b], fmap[b][f]) if np.isfinite(fmap[b][f]) else None
        if va is not None and vb is not None:
            A.append(va[:2]); B.append(vb[:2])
    return np.array(A), np.array(B)


def epi_d(xa, xb, R, t, fa, fb):
    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
    lb = xa @ E.T
    la = xb @ E
    s = np.sum(xb * lb, 1)
    return 0.5 * (np.abs(s) / np.hypot(lb[:, 0], lb[:, 1]) * fb + np.abs(s) / np.hypot(la[:, 0], la[:, 1]) * fa)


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
    for c in ("cam1", "cam2"):
        j = json.loads((W / f"calib_{c}.json").read_text(encoding="utf-8"))
        cal[c] = {"K": np.array(j["K" + sfx]), "dist": np.array(j["dist" + sfx]), "R": np.array(j["R" + sfx]), "t": np.array(j["t" + sfx])}
    takes = json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]
    res = {}
    for tk in takes:
        Z = {}
        for c in ("cam1", "cam2"):
            p = W / "ball2d" / c / (pathlib.Path(tk["cams"][c]["name"]).stem + ".npz")
            if p.exists():
                z = np.load(p); Z[c] = {k: z[k] for k in ("cx", "cy", "r", "score")}
        if len(Z) < 2:
            continue
        clock = TakeClock(W, tk["take_id"])
        f1 = np.arange(len(Z["cam1"]["cx"]))
        fmap = {"cam1": f1.astype(float), "cam2": clock.map_frame("cam2", f1)}
        A, B = pairs(Z, fmap, "cam1", "cam2", len(f1))
        if len(A) < 50:
            continue
        xa = np.c_[cv2.undistortPoints(A[:, None], cal["cam1"]["K"], cal["cam1"]["dist"]).reshape(-1, 2), np.ones(len(A))]
        xb = np.c_[cv2.undistortPoints(B[:, None], cal["cam2"]["K"], cal["cam2"]["dist"]).reshape(-1, 2), np.ones(len(B))]
        fa, fb = cal["cam1"]["K"][0, 0], cal["cam2"]["K"][0, 0]
        R0, t0 = cal["cam2"]["R"], cal["cam2"]["t"]
        d0 = epi_d(xa, xb, R0, t0, fa, fb)

        def r(w):
            dR = Rot.from_rotvec(w).as_matrix()
            return epi_d(xa, xb, dR @ R0, dR @ t0, fa, fb)

        sol = least_squares(r, np.zeros(3), loss="soft_l1", f_scale=3.0)
        d1 = r(sol.x)
        ang = float(np.degrees(np.linalg.norm(sol.x)))
        res[tk["take_id"]] = {"n": int(len(A)), "epi_median_px_before": float(np.median(d0)), "epi_median_px_after": float(np.median(d1)),
                              "cam2_rotation_fix_deg": ang, "rotvec": sol.x.tolist()}
        print(f"{tk['take_id']:<12} n={len(A):5d} epi median {np.median(d0):6.1f} -> {np.median(d1):5.1f} px with cam2 rotation {ang:5.2f} deg", flush=True)
    (W / f"epi_fix_scan_{a.calib_key}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Triangulate the ball centre in one take from the 2-D circle tracks (ball_track.py output)
and the rig calibration; report reprojection error, recovered ball radius, and a sync
check (shift camX's offset by +-k frames: the error should be smallest at 0).

Usage: python ball_tri.py --work WORK_DIR --take 02_C0b_1 [--calib-key start]
Reads WORK/takes.json, WORK/sync.json, WORK/calib_cam{1,2,3}.json, WORK/ball2d/camX/<stem>.npz
"""
import argparse, json, pathlib
import sys
import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from timebase import TakeClock

CAMS = ("cam1", "cam2", "cam3")
BALL_R_MM = 35.0  # tennis ball, 7.0 cm measured diameter
MIN_SCORE = 0.5   # RANSAC circle inlier fraction needed (hand occlusion lowers it)


def interp_track(z, g):
    f0 = int(np.floor(g))
    a = g - f0
    if f0 < 0 or f0 + 1 >= len(z["cx"]):
        return None
    v0 = np.array([z["cx"][f0], z["cy"][f0], z["r"][f0]])
    v1 = np.array([z["cx"][f0 + 1], z["cy"][f0 + 1], z["r"][f0 + 1]])
    if not (np.all(np.isfinite(v0)) and np.all(np.isfinite(v1))):
        return None
    if min(z["score"][f0], z["score"][f0 + 1]) < MIN_SCORE:
        return None
    return (1 - a) * v0 + a * v1


def tri(nrm, Ps):
    A = []
    for uv, P in zip(nrm, Ps):
        A.append(uv[0] * P[2] - P[0])
        A.append(uv[1] * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.array(A))
    return Vt[-1, :3] / Vt[-1, 3]


def run(Z, cal, fmap, shift=None, collect=False):
    """fmap[c][f1] = fractional frame of camera c at cam1 frame f1 (PTS-based)."""
    shift = shift or {}
    errs, radii, pts = [], {c: [] for c in CAMS}, []
    loo = {c: [] for c in CAMS}
    n1 = len(Z["cam1"]["cx"])
    for f in range(n1):
        obs = {}
        for c in CAMS:
            g = fmap[c][f] + shift.get(c, 0.0)
            v = interp_track(Z[c], g) if np.isfinite(g) else None
            if v is not None:
                obs[c] = v
        if len(obs) < 3:
            continue
        nrm = [cv2.undistortPoints(obs[c][None, None, :2], cal[c]["K"], cal[c]["dist"]).ravel() for c in CAMS]
        X = tri(nrm, [cal[c]["P"] for c in CAMS])
        # leave-one-out: triangulate from the other two cameras, distance to this camera's detection
        for i, c in enumerate(CAMS):
            o = [k for k in range(3) if k != i]
            X2 = tri([nrm[k] for k in o], [cal[CAMS[k]]["P"] for k in o])
            p2 = cv2.projectPoints(X2[None], cal[c]["rvec"], cal[c]["t"], cal[c]["K"], cal[c]["dist"])[0].ravel()
            loo[c].append(np.linalg.norm(p2 - obs[c][:2]))
        for c in CAMS:
            Xc = cal[c]["P"][:, :3] @ X + cal[c]["P"][:, 3]
            p = cv2.projectPoints(X[None], cal[c]["rvec"], cal[c]["t"], cal[c]["K"], cal[c]["dist"])[0].ravel()
            errs.append(np.linalg.norm(p - obs[c][:2]))
            radii[c].append(obs[c][2] * Xc[2] / cal[c]["K"][0, 0] * 1000)  # mm, small-angle approx
        pts.append((f, *X))
    if not errs:
        return None
    e = np.array(errs)
    ec = e.reshape(-1, 3)
    good = ec.max(1) < 15.0  # frames where all three detections agree (rejects wrong blobs, e.g. cam3's yellow chair)
    eg = ec[good]
    out = {"n_frames": len(pts), "reproj_rms_px": float(np.sqrt(np.mean(e ** 2))), "reproj_median_px": float(np.median(e)),
           "reproj_median_px_per_cam": {c: float(np.median(ec[:, i])) for i, c in enumerate(CAMS)},
           "leave_one_out_median_px": {c: float(np.median(loo[c])) for c in CAMS},
           "consistent_frames_frac": float(good.mean()),
           "consistent_frames_reproj_rms_px": float(np.sqrt(np.mean(eg ** 2))) if good.any() else None,
           "consistent_frames_reproj_median_px": float(np.median(eg)) if good.any() else None,
           "consistent_frames_radius_mm_median": ({c: float(np.median(np.array(radii[c])[good])) for c in CAMS} if good.any() else None),
           "radius_mm_median": {c: float(np.median(radii[c])) for c in CAMS}}
    if collect:
        out["points"] = np.array(pts)
    return out


def epipolar(Z, cal, fmap):
    """Per camera pair: symmetric epipolar distance (px) of the ball centres, using every
    frame where both cameras have a detection (independent of the third camera)."""
    out = {}
    n1 = len(Z["cam1"]["cx"])
    for a, b in (("cam1", "cam2"), ("cam1", "cam3"), ("cam2", "cam3")):
        Ta = np.eye(4); Ta[:3] = cal[a]["P"]
        Tb = np.eye(4); Tb[:3] = cal[b]["P"]
        T = Tb @ np.linalg.inv(Ta)  # a -> b
        t = T[:3, 3]
        E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ T[:3, :3]
        d = []
        for f in range(n1):
            va = interp_track(Z[a], fmap[a][f]) if np.isfinite(fmap[a][f]) else None
            vb = interp_track(Z[b], fmap[b][f]) if np.isfinite(fmap[b][f]) else None
            if va is None or vb is None:
                continue
            xa = np.r_[cv2.undistortPoints(va[None, None, :2], cal[a]["K"], cal[a]["dist"]).ravel(), 1]
            xb = np.r_[cv2.undistortPoints(vb[None, None, :2], cal[b]["K"], cal[b]["dist"]).ravel(), 1]
            lb = E @ xa
            la = E.T @ xb
            db = abs(xb @ lb) / np.hypot(lb[0], lb[1]) * cal[b]["K"][0, 0]
            da = abs(xa @ la) / np.hypot(la[0], la[1]) * cal[a]["K"][0, 0]
            d.append(0.5 * (da + db))
        d = np.array(d)
        out[f"{a}-{b}"] = {"n": int(len(d)), "median_px": float(np.median(d)) if len(d) else None,
                           "p25_px": float(np.percentile(d, 25)) if len(d) else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--take", required=True)
    ap.add_argument("--calib-key", default="start", choices=["start", "end"])
    ap.add_argument("--min-score", type=float, default=0.5)
    a = ap.parse_args()
    globals()["MIN_SCORE"] = a.min_score
    W = pathlib.Path(a.work)
    take = {t["take_id"]: t for t in json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]}[a.take]
    clock = TakeClock(W, a.take)
    cal, Z = {}, {}
    for c in CAMS:
        j = json.loads((W / f"calib_{c}.json").read_text(encoding="utf-8"))
        sfx = "" if a.calib_key == "start" else "_end"
        K, dist = np.array(j["K" + sfx]), np.array(j["dist" + sfx])
        R, t = np.array(j["R" + sfx]), np.array(j["t" + sfx])
        cal[c] = {"K": K, "dist": dist, "P": np.c_[R, t], "rvec": cv2.Rodrigues(R)[0], "t": t}
        z = np.load(W / "ball2d" / c / (pathlib.Path(take["cams"][c]["name"]).stem + ".npz"))
        Z[c] = {k: z[k] for k in ("cx", "cy", "r", "score")}
    f1 = np.arange(len(Z["cam1"]["cx"]))
    fmap = {"cam1": f1.astype(float), **{c: clock.map_frame(c, f1) for c in ("cam2", "cam3")}}
    base = run(Z, cal, fmap, collect=True)
    pts = base.pop("points")
    base["epipolar"] = epipolar(Z, cal, fmap)
    print(f"{a.take} ({a.calib_key} calib): {json.dumps(base)}")
    sweep = {}
    for c in ("cam2", "cam3"):
        sweep[c] = []
        for s in np.arange(-4, 4.01, 1.0):
            v = run(Z, cal, fmap, {c: s})
            sweep[c].append([float(s), v["reproj_rms_px"] if v else None])
        best = min((q for q in sweep[c] if q[1] is not None), key=lambda q: q[1])
        print(f"  sync sweep {c}: " + " ".join(f"{q[0]:+.0f}:{q[1]:.2f}" for q in sweep[c] if q[1] is not None) + f"  best {best[0]:+.0f}")
    # path extent
    ext = (pts[:, 1:].max(0) - pts[:, 1:].min(0)) * 1000
    base["path_extent_mm_cam1_xyz"] = ext.tolist()
    base["sync_sweep_rms_px"] = sweep
    out = W / f"ball_tri_{a.take}_{a.calib_key}.json"
    out.write_text(json.dumps(base, indent=1), encoding="utf-8")
    np.save(W / f"ball_tri_{a.take}_{a.calib_key}.npy", pts)
    print("  saved", out.name)


if __name__ == "__main__":
    main()

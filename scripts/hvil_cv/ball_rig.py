"""Per-take extrinsic refinement and 3-D ball centre from three synchronised views.

The checkerboard (C0a) gives good intrinsics and a start-of-session rig, but the phones were
nudged between takes (cam1-cam2 epipolar errors of 35-46 px in some takes). Within a take the
ball centre is a moving point seen by all three cameras, so each take's cam2/cam3 poses are
re-estimated from the ball track itself: alternate (1) DLT triangulation of the ball centre and
(2) a robust least-squares update of a small rotation + translation for cam2 and cam3, with a
prior that keeps the translation near the checkerboard rig (this fixes the gauge/scale).
cam1 stays the reference frame and its intrinsics are not changed.

Usage: python ball_rig.py [TAKE_ID ...]   (default: all takes). Outputs work/ball3d/<take>.npz
"""
import json, pathlib, sys
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from timebase import TakeClock  # noqa: E402

W = pathlib.Path(__file__).resolve().parents[3] / "human_video_il" / "work"
CAMS = ("cam1", "cam2", "cam3")
BALL_R = 0.035


def load_calib():
    out = {}
    for c in CAMS:
        j = json.loads((W / f"calib_{c}.json").read_text(encoding="utf-8"))
        out[c] = dict(K=np.array(j["K"], float), dist=np.array(j["dist"], float).ravel(),
                      R=np.array(j["R"], float), t=np.array(j["t"], float).ravel())
    return out


def undistort(cal, uv):
    return cv2.undistortPoints(uv.reshape(-1, 1, 2), cal["K"], cal["dist"]).reshape(-1, 2)


def triangulate(norm_pts, Rs, ts, valid):
    """DLT per frame. norm_pts: dict cam -> (N,2) normalised coords; valid: dict cam -> (N,) bool."""
    n = len(next(iter(norm_pts.values())))
    X = np.full((n, 3), np.nan)
    for k in range(n):
        rows = []
        for c in CAMS:
            if not valid[c][k]:
                continue
            P = np.c_[Rs[c], ts[c]]
            x, y = norm_pts[c][k]
            rows += [x * P[2] - P[0], y * P[2] - P[1]]
        if len(rows) >= 4:
            _, _, vt = np.linalg.svd(np.array(rows))
            h = vt[-1]
            if abs(h[3]) > 1e-12:
                X[k] = h[:3] / h[3]
    return X


def project_norm(X, R, t):
    Y = X @ R.T + t
    return Y[:, :2] / Y[:, 2:3]


def interp_track(z, frames):
    """Linear interpolation of a 2-D circle track at fractional frame indices (nan if a neighbour is missing)."""
    n = len(z["cx"])
    f0 = np.floor(frames)
    a = frames - f0
    out = np.full((len(frames), 3), np.nan)
    ok = np.isfinite(frames) & (f0 >= 0) & (f0 < n - 1)
    i = f0[ok].astype(int)
    for j, key in enumerate(("cx", "cy", "r")):
        v0, v1 = z[key][i], z[key][i + 1]
        out[ok, j] = (1 - a[ok]) * v0 + a[ok] * v1
    return out


def solve_take(take, calib, step=2, iters=6, t_prior_m=0.02):
    tid = take["take_id"]
    clock = TakeClock(W, tid)
    tr = {}
    for c in CAMS:
        p = W / "ball2d" / c / (pathlib.Path(take["cams"][c]["name"]).stem + ".npz")
        if not p.exists():
            return None, f"{tid}: missing ball2d for {c}"
        tr[c] = dict(np.load(p))
    f1 = np.arange(0, len(tr["cam1"]["cx"]), step, dtype=float)
    uv = {"cam1": np.c_[tr["cam1"]["cx"][f1.astype(int)], tr["cam1"]["cy"][f1.astype(int)], tr["cam1"]["r"][f1.astype(int)]]}
    t1 = clock.time_of("cam1", f1)
    sync = {t["take_id"]: t for t in json.loads((W / "sync.json").read_text(encoding="utf-8"))["takes"]}[tid]
    shifts = {}
    for c in ("cam2", "cam3"):
        method = sync["cams"][c].get("method", "")
        # audio sync is trusted; a fallback (creation time) can be off by up to ~1 s, so search it
        cand = [0.0] if method.startswith("audio") or method.startswith("via") else list(np.arange(-1.3, 1.3001, 1 / 59.94))
        best = (np.inf, 0.0)
        for ds in cand:
            u = interp_track(tr[c], clock.frame_at(c, t1 + ds))
            ok = np.isfinite(u).all(1) & np.isfinite(uv["cam1"]).all(1)
            if ok.sum() < 50:
                continue
            n1 = undistort(calib["cam1"], uv["cam1"][ok, :2]); nc = undistort(calib[c], u[ok, :2])
            # epipolar residual with the checkerboard rig (relative pose cam1 -> c)
            R, t = calib[c]["R"], calib[c]["t"]
            E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
            a = np.c_[nc, np.ones(len(nc))]; b = np.c_[n1, np.ones(len(n1))]
            l = b @ E.T
            d = np.abs(np.sum(a * l, 1)) / np.hypot(l[:, 0], l[:, 1])
            score = float(np.median(d))
            if score < best[0]:
                best = (score, ds)
        shifts[c] = best[1]
        uv[c] = interp_track(tr[c], clock.frame_at(c, t1 + best[1]))
    valid = {c: np.isfinite(uv[c]).all(1) for c in CAMS}
    # reject radius outliers per camera (wrong blob)
    for c in CAMS:
        r = uv[c][:, 2]
        med = np.nanmedian(r[valid[c]]) if valid[c].any() else np.nan
        valid[c] &= np.abs(r - med) < 0.35 * med
    norm = {c: np.where(valid[c][:, None], undistort(calib[c], np.nan_to_num(uv[c][:, :2])), np.nan) for c in CAMS}
    R0 = {c: calib[c]["R"] for c in CAMS}
    t0 = {c: calib[c]["t"] for c in CAMS}
    params = np.zeros(12)

    def poses(p):
        Rs, ts = {"cam1": R0["cam1"], }, {"cam1": t0["cam1"]}
        for j, c in enumerate(("cam2", "cam3")):
            dR = Rot.from_rotvec(p[6 * j:6 * j + 3]).as_matrix()
            Rs[c] = dR @ R0[c]
            ts[c] = dR @ t0[c] + p[6 * j + 3:6 * j + 6]
        return Rs, ts

    all3 = valid["cam1"] & valid["cam2"] & valid["cam3"]
    hist = []
    for it in range(iters):
        Rs, ts = poses(params)
        X = triangulate(norm, Rs, ts, {c: all3 for c in CAMS})
        use = all3 & np.isfinite(X).all(1)
        if use.sum() < 30:
            return None, f"{tid}: only {use.sum()} frames with all three views"
        Xu = X[use]

        def resid(p):
            Rs_, ts_ = poses(p)
            res = []
            for c in ("cam2", "cam3"):
                res.append((project_norm(Xu, Rs_[c], ts_[c]) - norm[c][use]).ravel() * calib[c]["K"][0, 0])
            res.append(p[[3, 4, 5, 9, 10, 11]] / t_prior_m * 5.0)  # px-equivalent prior on translation drift
            return np.concatenate(res)

        sol = least_squares(resid, params, loss="huber", f_scale=3.0)
        params = sol.x
        hist.append(float(np.sqrt(np.mean(sol.fun[:-6] ** 2))))
    Rs, ts = poses(params)
    # final triangulation with every frame that has >= 2 valid views
    X = triangulate(norm, Rs, ts, valid)
    nviews = sum(valid[c].astype(int) for c in CAMS)
    reproj = {}
    for c in CAMS:
        m = valid[c] & np.isfinite(X).all(1)
        e = np.linalg.norm(project_norm(X[m], Rs[c], ts[c]) - norm[c][m], axis=1) * calib[c]["K"][0, 0]
        reproj[c] = float(np.median(e)) if len(e) else np.nan
    # radius-implied depth vs triangulated depth (cam1), as an independent scale check
    m = valid["cam1"] & np.isfinite(X).all(1)
    z_tri = (X[m] @ Rs["cam1"].T + ts["cam1"])[:, 2]
    z_rad = calib["cam1"]["K"][0, 0] * BALL_R / uv["cam1"][m, 2]
    drift_deg = [np.degrees(np.linalg.norm(params[0:3])), np.degrees(np.linalg.norm(params[6:9]))]
    drift_mm = [1000 * np.linalg.norm(params[3:6]), 1000 * np.linalg.norm(params[9:12])]
    trusted = max(drift_deg) < 6.0 and max(drift_mm) < 60.0
    np.savez(W / "ball3d" / f"{tid}.npz", t=t1, frame_cam1=f1, X_cam1=X, nviews=nviews,
             R2=Rs["cam2"], t2=ts["cam2"], R3=Rs["cam3"], t3=ts["cam3"], params=params,
             sync_shift_cam2=shifts["cam2"], sync_shift_cam3=shifts["cam3"], trusted=trusted)
    rep = dict(take=tid, trusted=bool(trusted), sync_shift_s={k: round(float(v), 3) for k, v in shifts.items()},
               frames=int(len(f1)), all3=int(all3.sum()), ge2=int((nviews >= 2).sum()),
               rms_px_iter=hist, reproj_median_px=reproj,
               drift_cam2_deg=float(np.degrees(np.linalg.norm(params[0:3]))), drift_cam2_mm=float(1000 * np.linalg.norm(params[3:6])),
               drift_cam3_deg=float(np.degrees(np.linalg.norm(params[6:9]))), drift_cam3_mm=float(1000 * np.linalg.norm(params[9:12])),
               depth_ratio_radius_over_tri=float(np.median(z_rad / z_tri)) if len(z_tri) else np.nan)
    return rep, None


def main():
    (W / "ball3d").mkdir(exist_ok=True)
    takes = json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]
    want = set(sys.argv[1:])
    calib = load_calib()
    reps = []
    for take in takes:
        if want and take["take_id"] not in want:
            continue
        rep, err = solve_take(take, calib)
        if err:
            print(err, flush=True)
            continue
        reps.append(rep)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rep.items() if k != "rms_px_iter"}, ensure_ascii=False), flush=True)
    out = W / "ball3d" / ("report.json" if not want else "report_partial.json")
    out.write_text(json.dumps(reps, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

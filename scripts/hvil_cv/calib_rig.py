"""Intrinsics + extrinsics of the three-phone rig from one synchronized C0a take.

Inputs: board caches from detect_board.py (every frame, canonical corner order),
sync.json + per-frame PTS (timebase.TakeClock: t_camX = t_cam1 + delta_s on real frame times).
Steps:
 1. intrinsics per camera (calibrateCamera on <= MAXV slow-moving, spread-out views;
    worst 10 % views dropped, refit);
 2. synchronized observations: for each cam1 frame with a board, camX corners are
    linearly interpolated at the synchronised fractional frame; only slow board
    motion (< MOTION px/frame in every cam) is kept;
 3. pairwise init (per-frame PnP -> median relative pose) + cv2.stereoCalibrate
    (fixed intrinsics) for reference;
 4. joint bundle adjustment (cam2, cam3 poses w.r.t. cam1 + one board pose per
    timestamp, intrinsics fixed), Huber loss;
 5. validation on held-out timestamps: multi-view triangulation of the corners,
    reprojection error and recovered square size; sync check by shifting camX's time
    offset by +-k frames and re-measuring triangulation reprojection error;
 6. world frame from the last long static board pose (board flat on the table):
    origin = board corner 0, z = board normal towards the cameras.

Usage: python calib_rig.py --board-dir work/board --tag start --take 01_C0a_1 --sync work/sync.json --out work/rig_start.json
"""
import argparse, json, pathlib, sys
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from detect_board import board_points, SQUARE_M, PATTERN
from calib_intrinsics import spread_select
from timebase import TakeClock

CAMS = ("cam1", "cam2", "cam3")
MOTION = 1.5     # px per frame, max corner motion allowed for synced observations
MAXV = 60


def load(board_dir, cam, tag):
    z = np.load(pathlib.Path(board_dir) / f"{cam}_{tag}.npz")
    d = {k: z[k] for k in z.files}
    d["idx"] = {int(f): i for i, f in enumerate(d["frame"])}
    return d


def motion_at(d, f):
    """max corner displacement per frame around integer frame f (needs f-1 or f+1)."""
    i = d["idx"].get(f)
    if i is None:
        return np.inf
    m = []
    for g in (f - 1, f + 1):
        j = d["idx"].get(g)
        if j is not None:
            m.append(np.abs(d["corners"][j] - d["corners"][i]).max())
    return max(m) if m else np.inf


def interp(d, g):
    if not np.isfinite(g):
        return None, np.inf
    f0 = int(np.floor(g))
    a = g - f0
    i, j = d["idx"].get(f0), d["idx"].get(f0 + 1)
    if i is None or j is None:
        return None, np.inf
    c0, c1 = d["corners"][i], d["corners"][j]
    return (1 - a) * c0 + a * c1, float(np.abs(c1 - c0).max())


# Phone video frames: square pixels, negligible tangential distortion. The C0a takes have
# little pose diversity (board mostly flat on the lap, large in the frame), so the free
# 5-term model is ill-conditioned (fy drifted to 2500-6700 px, cam3 cy to 970 px); constrain
# it to f (fx=fy), k1, k2 with the principal point at the image centre (intr_compare.py:
# held-out error within 0.01-0.06 px of the free-pp model, focal lengths stable start/end).
INTR_FLAGS = (cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3 |
              cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_USE_INTRINSIC_GUESS)


def intrinsics(ds, size, max_motion=3.0):
    """ds: list of board caches (one session, or several sessions of the same phone)."""
    objp = board_points()
    found = []
    for d in ds:
        for i, f in enumerate(d["frame"]):
            if motion_at(d, int(f)) < max_motion:
                found.append({"frame": int(f), "corners": d["corners"][i].reshape(-1, 1, 2), "sharp": d["sharp"][i]})
    sel = spread_select(found, MAXV)
    obj = [objp] * len(sel)
    img = [f["corners"].astype(np.float32) for f in sel]
    K0 = np.array([[1600.0, 0, size[0] / 2], [0, 1600.0, size[1] / 2], [0, 0, 1]])
    rms, K, dist, rv, tv = cv2.calibrateCamera(obj, img, size, K0.copy(), None, flags=INTR_FLAGS)
    per = [float(np.sqrt(np.mean(np.sum((cv2.projectPoints(o, r, t, K, dist)[0] - ip) ** 2, axis=2))))
           for o, ip, r, t in zip(obj, img, rv, tv)]
    keep = [i for i, e in enumerate(per) if e <= np.percentile(per, 90)]
    rms, K, dist, rv, tv, sdi, sde, pve = cv2.calibrateCameraExtended(
        [obj[i] for i in keep], [img[i] for i in keep], size, K0.copy(), None, flags=INTR_FLAGS)
    std = sdi.ravel()
    return {"K": K, "dist": dist.ravel(), "rms": float(rms), "views_used": len(keep), "views_candidates": len(found),
            "std_fx_fy_cx_cy": std[:4].tolist(), "frames": [sel[i]["frame"] for i in keep]}


def rt_to_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3))[0]
    T[:3, 3] = np.asarray(tvec, float).ravel()
    return T


def T_to_rt(T):
    return cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3].copy()


def pnp(K, dist, corners):
    ok, r, t = cv2.solvePnP(board_points(), corners.reshape(-1, 1, 2).astype(np.float64), K, dist, flags=cv2.SOLVEPNP_IPPE)
    ok, r, t = cv2.solvePnP(board_points(), corners.reshape(-1, 1, 2).astype(np.float64), K, dist, r, t, True, cv2.SOLVEPNP_ITERATIVE)
    return rt_to_T(r, t)


def avg_T(Ts):
    q = Rot.from_matrix(np.array([T[:3, :3] for T in Ts])).mean().as_matrix()
    T = np.eye(4)
    T[:3, :3] = q
    T[:3, 3] = np.median(np.array([T_[:3, 3] for T_ in Ts]), axis=0)
    return T


def project(P, K, dist, rvec, tvec):
    return cv2.projectPoints(P, rvec, tvec, K, dist)[0].reshape(-1, 2)


def bundle(obs, intr, T_init, board_init):
    """obs: list of (ts_index, cam, corners(54,2)). Params: [cam2 6, cam3 6, board_k 6 ...]."""
    objp = board_points().astype(np.float64)
    nb = len(board_init)
    x0 = []
    for c in ("cam2", "cam3"):
        r, t = T_to_rt(T_init[c])
        x0 += list(r) + list(t)
    for T in board_init:
        r, t = T_to_rt(T)
        x0 += list(r) + list(t)
    x0 = np.array(x0)
    cam_off = {"cam2": 0, "cam3": 6}

    def unpack(x):
        Tc = {"cam1": np.eye(4)}
        for c in ("cam2", "cam3"):
            Tc[c] = rt_to_T(x[cam_off[c]:cam_off[c] + 3], x[cam_off[c] + 3:cam_off[c] + 6])
        Tb = [rt_to_T(x[12 + 6 * k:15 + 6 * k], x[15 + 6 * k:18 + 6 * k]) for k in range(nb)]
        return Tc, Tb

    def resid(x):
        Tc, Tb = unpack(x)
        out = []
        for k, cam, uv in obs:
            T = Tc[cam] @ Tb[k]
            r, t = T_to_rt(T)
            out.append((project(objp, intr[cam]["K"], intr[cam]["dist"], r, t) - uv).ravel())
        return np.concatenate(out)

    m = len(obs) * 108
    S = lil_matrix((m, len(x0)), dtype=int)
    for n, (k, cam, _) in enumerate(obs):
        rows = slice(n * 108, (n + 1) * 108)
        if cam != "cam1":
            S[rows, cam_off[cam]:cam_off[cam] + 6] = 1
        S[rows, 12 + 6 * k:18 + 6 * k] = 1
    sol = least_squares(resid, x0, jac_sparsity=S, loss="linear", x_scale="jac", ftol=1e-8, xtol=1e-10, max_nfev=150, verbose=0)
    print(f"   least_squares: status {sol.status}, nfev {sol.nfev}, cost {sol.cost:.1f} ({sol.message})", flush=True)
    Tc, Tb = unpack(sol.x)
    r = sol.fun.reshape(-1, 54, 2)
    per_cam = {}
    for cam in CAMS:
        sel = [n for n, o in enumerate(obs) if o[1] == cam]
        e = np.linalg.norm(r[sel], axis=2)
        per_cam[cam] = {"rms_px": float(np.sqrt(np.mean(e ** 2))), "median_px": float(np.median(e)), "n_views": len(sel)}
    return Tc, Tb, per_cam


def triangulate(uvs, Ps):
    """uvs: list of (n,2) undistorted normalized coords; Ps: list of 3x4 [R|t]. DLT per point."""
    n = uvs[0].shape[0]
    X = np.zeros((n, 3))
    for p in range(n):
        A = []
        for uv, P in zip(uvs, Ps):
            A.append(uv[p, 0] * P[2] - P[0])
            A.append(uv[p, 1] * P[2] - P[1])
        _, _, Vt = np.linalg.svd(np.array(A))
        X[p] = Vt[-1, :3] / Vt[-1, 3]
    return X


def tri_eval(frames, D, mapf, intr, Tc, shift=None):
    """triangulate all-three-camera timestamps; returns reproj rms, square size stats."""
    shift = shift or {}
    errs, sq, n = [], [], 0
    for f in frames:
        uv = {"cam1": D["cam1"]["corners"][D["cam1"]["idx"][f]].astype(np.float64)}
        ok = True
        for c in ("cam2", "cam3"):
            u, _ = interp(D[c], mapf(c, f) + shift.get(c, 0.0))
            if u is None:
                ok = False
                break
            uv[c] = u.astype(np.float64)
        if not ok:
            continue
        nrm = [cv2.undistortPoints(uv[c].reshape(-1, 1, 2), intr[c]["K"], intr[c]["dist"]).reshape(-1, 2) for c in CAMS]
        X = triangulate(nrm, [Tc[c][:3] for c in CAMS])
        for c in CAMS:
            r, t = T_to_rt(Tc[c])
            errs.append(np.linalg.norm(project(X, intr[c]["K"], intr[c]["dist"], r, t) - uv[c], axis=1))
        g = X.reshape(PATTERN[1], PATTERN[0], 3)
        sq += list(np.linalg.norm(np.diff(g, axis=1), axis=2).ravel()) + list(np.linalg.norm(np.diff(g, axis=0), axis=2).ravel())
        n += 1
    if n == 0:
        return None
    e = np.concatenate(errs)
    sq = np.array(sq)
    return {"n_frames": n, "reproj_rms_px": float(np.sqrt(np.mean(e ** 2))), "reproj_median_px": float(np.median(e)),
            "square_mm_mean": float(sq.mean() * 1000), "square_mm_std": float(sq.std() * 1000)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--take", required=True)
    ap.add_argument("--sync", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-ts", type=int, default=240)
    ap.add_argument("--intr-tags", default="", help="sessions pooled for intrinsics, e.g. start,end (default: this one)")
    ap.add_argument("--motion", type=float, default=MOTION, help="max corner motion px/frame for synced observations")
    ap.add_argument("--latency", default="", help="extra per-camera offset in frames, e.g. cam2=-0.5,cam3=0")
    a = ap.parse_args()
    D = {c: load(a.board_dir, c, a.tag) for c in CAMS}
    size = tuple(int(v) for v in D["cam1"]["size"])
    sync = {t["take_id"]: t for t in json.loads(pathlib.Path(a.sync).read_text(encoding="utf-8"))["takes"]}[a.take]
    clock = TakeClock(pathlib.Path(a.sync).parent, a.take)
    lat = {"cam1": 0.0}
    for kv in (a.latency or "").split(","):
        if kv:
            k, v = kv.split("=")
            lat[k] = float(v)

    def mapf(c, f):
        return float(clock.map_frame(c, f)) + lat.get(c, 0.0) if c != "cam1" else float(f)

    rep = {"take": a.take, "tag": a.tag, "delta_s": {c: sync["cams"][c]["delta_s"] for c in CAMS},
           "extra_offset_frames": lat, "time_mapping": "per-frame PTS (timebase.TakeClock)",
           "detections": {c: int(len(D[c]["frame"])) for c in CAMS}}

    # 1. intrinsics
    intr = {}
    itags = a.intr_tags.split(",") if a.intr_tags else [a.tag]
    for c in CAMS:
        intr[c] = intrinsics([D[c] if t == a.tag else load(a.board_dir, c, t) for t in itags], size)
        K = intr[c]["K"]
        print(f"{c}: intrinsics ({'+'.join(itags)}) rms {intr[c]['rms']:.3f}px fx {K[0,0]:.1f} fy {K[1,1]:.1f} cx {K[0,2]:.1f} cy {K[1,2]:.1f} "
              f"(std f {intr[c]['std_fx_fy_cx_cy'][1]:.1f} cx {intr[c]['std_fx_fy_cx_cy'][2]:.1f} cy {intr[c]['std_fx_fy_cx_cy'][3]:.1f}) "
              f"dist {np.round(intr[c]['dist'], 4).tolist()} views {intr[c]['views_used']}/{intr[c]['views_candidates']}", flush=True)
    rep["intrinsics_sessions"] = itags
    rep["intrinsics"] = {c: {"K": intr[c]["K"].tolist(), "dist": intr[c]["dist"].tolist(), "rms_px": intr[c]["rms"],
                             "views_used": intr[c]["views_used"], "std_fx_fy_cx_cy": intr[c]["std_fx_fy_cx_cy"],
                             "model": "fx=fy, principal point fixed at image centre, no tangential, k3=0 (f,k1,k2 free)"} for c in CAMS}

    # 2. synchronized observations
    ts = []
    for f in D["cam1"]["frame"]:
        f = int(f)
        m1 = motion_at(D["cam1"], f)
        if m1 > a.motion:
            continue
        rec = {"f": f, "uv": {"cam1": D["cam1"]["corners"][D["cam1"]["idx"][f]].astype(np.float64)}}
        for c in ("cam2", "cam3"):
            u, m = interp(D[c], mapf(c, f))
            if u is not None and m <= a.motion:
                rec["uv"][c] = u.astype(np.float64)
        if len(rec["uv"]) >= 2:
            ts.append(rec)
    pair_counts = {f"cam1+{c}": sum(c in r["uv"] for r in ts) for c in ("cam2", "cam3")}
    pair_counts["all3"] = sum(len(r["uv"]) == 3 for r in ts)
    print("synced slow-motion timestamps:", pair_counts, flush=True)
    rep["synced_counts"] = pair_counts

    # 3. pairwise init + stereoCalibrate reference
    T_init, stereo = {}, {}
    for c in ("cam2", "cam3"):
        rel, o1, ox, i1, ix = [], [], [], [], []
        for r in ts:
            if c in r["uv"]:
                rel.append(pnp(intr[c]["K"], intr[c]["dist"], r["uv"][c]) @ np.linalg.inv(pnp(intr["cam1"]["K"], intr["cam1"]["dist"], r["uv"]["cam1"])))
                i1.append(r["uv"]["cam1"].reshape(-1, 1, 2).astype(np.float32))
                ix.append(r["uv"][c].reshape(-1, 1, 2).astype(np.float32))
        T_init[c] = avg_T(rel)
        sub = np.linspace(0, len(i1) - 1, min(len(i1), 150)).astype(int)
        rms, *_k, R, t, E, F = cv2.stereoCalibrate([board_points()] * len(sub), [i1[k] for k in sub], [ix[k] for k in sub],
                                                    intr["cam1"]["K"], intr["cam1"]["dist"], intr[c]["K"], intr[c]["dist"], size,
                                                    flags=cv2.CALIB_FIX_INTRINSIC)
        Ts = np.eye(4); Ts[:3, :3] = R; Ts[:3, 3] = t.ravel()
        dR = np.degrees(np.linalg.norm(Rot.from_matrix(Ts[:3, :3] @ T_init[c][:3, :3].T).as_rotvec()))
        stereo[c] = {"rms_px": float(rms), "n": int(len(sub)), "baseline_mm": float(np.linalg.norm(t) * 1000),
                     "vs_pnp_median_dt_mm": float(np.linalg.norm(Ts[:3, 3] - T_init[c][:3, 3]) * 1000), "vs_pnp_median_dR_deg": float(dR)}
        print(f"stereo cam1-{c}: rms {rms:.3f}px  baseline {np.linalg.norm(t)*1000:.1f} mm (pnp-median init differs {stereo[c]['vs_pnp_median_dt_mm']:.1f} mm, {dR:.2f} deg)", flush=True)
    rep["stereo_calibrate"] = stereo

    # prefilter: drop timestamps whose cam1 PnP fit is poor, and camX views inconsistent with
    # the pairwise initial pose (catches misdetections before the bundle adjustment)
    objp64 = board_points().astype(np.float64)
    kept, n_drop_ts, n_drop_v = [], 0, 0
    for r in ts:
        T1 = pnp(intr["cam1"]["K"], intr["cam1"]["dist"], r["uv"]["cam1"])
        rv, tv = T_to_rt(T1)
        e1 = np.sqrt(np.mean(np.sum((project(objp64, intr["cam1"]["K"], intr["cam1"]["dist"], rv, tv) - r["uv"]["cam1"]) ** 2, 1)))
        if e1 > 2.5:
            n_drop_ts += 1
            continue
        for c in [k for k in r["uv"] if k != "cam1"]:
            rv, tv = T_to_rt(T_init[c] @ T1)
            ec = np.sqrt(np.mean(np.sum((project(objp64, intr[c]["K"], intr[c]["dist"], rv, tv) - r["uv"][c]) ** 2, 1)))
            if ec > 15.0:
                del r["uv"][c]
                n_drop_v += 1
        if len(r["uv"]) >= 2:
            kept.append(r)
    print(f"prefilter: dropped {n_drop_ts} timestamps (cam1 PnP rms > 2.5 px), {n_drop_v} camX views (> 15 px from pairwise init); "
          f"{len(kept)} timestamps left", flush=True)
    rep["prefilter"] = {"dropped_timestamps": n_drop_ts, "dropped_views": n_drop_v, "kept": len(kept)}
    ts = kept

    # 4. bundle adjustment on a train split (every other timestamp), hold out the rest.
    # Timestamps containing cam2 are rarer (cam2 sees the flat board too obliquely), so they
    # are kept preferentially when subsampling.
    order = np.arange(len(ts))
    train_ids = order[::2]
    hold_ids = order[1::2]
    if len(train_ids) > a.max_ts:
        with2 = [i for i in train_ids if "cam2" in ts[i]["uv"]]
        rest = [i for i in train_ids if "cam2" not in ts[i]["uv"]]
        n2 = min(len(with2), a.max_ts // 2)
        pick2 = [with2[k] for k in np.linspace(0, len(with2) - 1, n2).astype(int)] if n2 else []
        pickr = [rest[k] for k in np.linspace(0, len(rest) - 1, a.max_ts - n2).astype(int)]
        train_ids = np.array(sorted(set(pick2) | set(pickr)))

    def build(ids, drop=frozenset()):
        obs, binit = [], []
        for k, i in enumerate(ids):
            r = ts[i]
            binit.append(pnp(intr["cam1"]["K"], intr["cam1"]["dist"], r["uv"]["cam1"]))
            for c, uv in r["uv"].items():
                if (i, c) not in drop:
                    obs.append((k, c, uv))
        return obs, binit

    obs, board_init = build(train_ids)
    Tc, Tb, per_cam = bundle(obs, intr, T_init, board_init)
    print("BA pass 1 reprojection:", json.dumps(per_cam), flush=True)
    # outlier views: per-view rms > 3x the camera's median view rms (and > 2 px)
    drop = set()
    for (k, c, uv) in obs:
        T = Tc[c] @ Tb[k]
        r_, t_ = T_to_rt(T)
        e = np.sqrt(np.mean(np.sum((project(board_points().astype(np.float64), intr[c]["K"], intr[c]["dist"], r_, t_) - uv) ** 2, 1)))
        if e > max(2.0, 3 * per_cam[c]["median_px"]):
            drop.add((int(train_ids[k]), c))
    if drop:
        obs, _ = build(train_ids, drop)
        # warm start from pass 1 (board poses too: a dropped cam1 view would give a bad PnP init)
        Tc, Tb, per_cam = bundle(obs, intr, Tc, Tb)
        print(f"BA pass 2 (dropped {len(drop)} views):", json.dumps(per_cam), flush=True)
    rep["bundle"] = {"n_timestamps": int(len(train_ids)), "per_cam": per_cam, "dropped_views": len(drop),
                     "motion_limit_px_per_frame": a.motion}
    for c in ("cam2", "cam3"):
        dR = np.degrees(np.linalg.norm(Rot.from_matrix(Tc[c][:3, :3] @ T_init[c][:3, :3].T).as_rotvec()))
        rep["bundle"][f"{c}_vs_init"] = {"dt_mm": float(np.linalg.norm(Tc[c][:3, 3] - T_init[c][:3, 3]) * 1000), "dR_deg": float(dR)}

    # 5. validation on held-out all-three timestamps
    hold_frames = [ts[i]["f"] for i in hold_ids if len(ts[i]["uv"]) == 3]
    all_frames = [int(f) for f in D["cam1"]["frame"]]
    val = tri_eval(hold_frames, D, mapf, intr, Tc)
    print("held-out triangulation (slow frames):", val, flush=True)
    val_all = tri_eval(all_frames, D, mapf, intr, Tc)
    print("triangulation, all frames incl. moving:", val_all, flush=True)
    rep["validation_heldout_slow"] = val
    rep["validation_all_frames"] = val_all
    # sync check: shift each camera's offset and re-measure on moving frames
    moving = [f for f in all_frames if 3.0 < motion_at(D["cam1"], f) < 40]
    sweep = {}
    for c in ("cam2", "cam3"):
        sweep[c] = []
        for s in np.arange(-3.0, 3.01, 0.5):
            v = tri_eval(moving[::2], D, mapf, intr, Tc, {c: s})
            if v:
                sweep[c].append([float(s), v["reproj_rms_px"], v["n_frames"]])
        best = min(sweep[c], key=lambda q: q[1])
        print(f"sync sweep {c}: best shift {best[0]:+.1f} frames (rms {best[1]:.2f}px); at 0: "
              f"{[q[1] for q in sweep[c] if q[0] == 0][0]:.2f}px; moving frames {len(moving[::2])}", flush=True)
    rep["sync_sweep_moving_frames"] = sweep

    # 6. world frame from last long static board segment seen by cam1
    st = [int(f) for f in D["cam1"]["frame"] if motion_at(D["cam1"], int(f)) < 0.3]
    segs, cur = [], []
    for f in st:
        if cur and f - cur[-1] > 3:
            segs.append(cur); cur = []
        cur.append(f)
    if cur:
        segs.append(cur)
    segs = [s for s in segs if len(s) > 60]
    world = None
    if segs:
        seg = segs[-1]
        mid = seg[len(seg) // 2]
        Tb1 = pnp(intr["cam1"]["K"], intr["cam1"]["dist"], D["cam1"]["corners"][D["cam1"]["idx"][mid]])  # board -> cam1
        # board z axis points into the board (away from viewer); world z = -board z (up)
        Rw = np.diag([1.0, -1.0, -1.0])  # rotate board frame 180 deg about x: z up, x along rows
        T_board_world = np.eye(4); T_board_world[:3, :3] = Rw  # world -> board coords
        T_c1_world = Tb1 @ T_board_world  # world -> cam1
        world = {"segment_frames_cam1": [seg[0], seg[-1]], "T_cam1_from_world": T_c1_world.tolist(), "cams": {}}
        for c in CAMS:
            T = Tc[c] @ T_c1_world  # world -> cam c
            C = -T[:3, :3].T @ T[:3, 3]
            axis = T[:3, :3].T @ np.array([0, 0, 1.0])  # optical axis in world
            world["cams"][c] = {"center_world_cm": (C * 100).tolist(),
                                "pitch_down_deg": float(np.degrees(np.arcsin(-axis[2]))),
                                "yaw_deg": float(np.degrees(np.arctan2(axis[1], axis[0])))}
            print(f"world {c}: centre {np.round(C*100,1)} cm, pitch down {world['cams'][c]['pitch_down_deg']:.1f} deg", flush=True)
    rep["world_from_flat_board"] = world

    # camera poses in cam1 frame
    rep["extrinsics"] = {}
    for c in CAMS:
        T = Tc[c]
        C = -T[:3, :3].T @ T[:3, 3]
        rep["extrinsics"][c] = {"R": T[:3, :3].tolist(), "t": T[:3, 3].tolist(), "center_in_cam1_m": C.tolist(),
                                "R_cam_to_cam1": T[:3, :3].T.tolist()}
    pathlib.Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    d = {c: np.linalg.norm(np.array(rep["extrinsics"][c]["center_in_cam1_m"]) - np.array(rep["extrinsics"][e]["center_in_cam1_m"])) * 100
         for c, e in (("cam2", "cam1"), ("cam3", "cam1"))}
    print("baselines cm: cam1-cam2 %.1f cam1-cam3 %.1f cam2-cam3 %.1f" % (
        d["cam2"], d["cam3"], np.linalg.norm(np.array(rep["extrinsics"]["cam2"]["center_in_cam1_m"]) - np.array(rep["extrinsics"]["cam3"]["center_in_cam1_m"])) * 100))


if __name__ == "__main__":
    main()

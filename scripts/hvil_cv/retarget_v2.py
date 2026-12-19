"""Retarget v2: solve a slowly varying ball offset delta(t) together with the Allegro joints.

v1 placed the ball by the human palm geometry (ball_sim = 8/7 * ball_h in the palm frame). The
human cups the ball close to the palm, the Allegro fingers are much longer, so v1 balls sit at
palm x = 23-117 mm, below the official drop height (world z = palm x >= 0.125 m) and the
fingertip targets are partly out of reach.

v2: ball_sim(t) = 8/7 * ball_h(t) + delta(t); fingertip targets move with the ball,
    target_f(t) = ball_sim(t) + 8/7 * (tip_h,f(t) - ball_h(t)),
so hand-ball relations are unchanged; only where the ball sits relative to the Allegro palm
changes. Block-coordinate descent per take:
  1. joints: the v1 retargeter (bounded LM, warm start) with targets at the current delta,
  2. delta per frame = mean over the 4 fingers of (Allegro tip - target) (the offset that best
     explains what the fingers can reach), blended with a prior toward the official grasp
     cache's median ball position for y, z (weight PRIOR_W relative to the 4 fingertips),
  3. delta low-passed over SMOOTH_S seconds (valid frames), then the ball x is clamped to
     [X_MIN, X_MAX] (official cache: 0.125-0.157 m),
repeated ITERS times, then a final joint solve. The palm frame (hence ball_quat) is unchanged.

Usage: python retarget_v2.py [TAKE ...]  -> human_video_il/takes_v2/<take>.npz + manifest.json
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import retarget as rtg  # noqa: E402
from allegro_fk import FINGERS, JOINT_NAMES, LOWER, UPPER  # noqa: E402
import export_takes as ex  # noqa: E402
from ball_rig import W  # noqa: E402
from hand3d import takes_index  # noqa: E402

OUT = W.parent / "takes_v2"
CACHE = pathlib.Path(__file__).resolve().parents[2] / "src/hw2_dexhand/assets/caches/allegro_ball_grasp_10k.npy"
X_MIN, X_MAX = 0.13, 0.157
PRIOR_W = 1.0
SMOOTH_S = 2.5
ITERS = 5
R_BALL, R_TIP = 0.040, 0.012          # sim ball radius, Allegro fingertip capsule radius (MJCF)


def tip_gaps(rt, Q, ball):
    """Signed gap (m) between each fingertip capsule and the sim ball surface, per frame and
    finger (ff, mf, rf, th); negative = the two shapes overlap."""
    g = np.full((len(Q), 4), np.nan)
    for k in np.flatnonzero(np.all(np.isfinite(Q), 1) & np.all(np.isfinite(ball), 1)):
        tip, _, _, RL = rt.kin(Q[k].reshape(4, 4))
        ax = RL[:, 3, :, 2]
        s = np.clip(np.einsum("fi,fi->f", ball[k] - tip, ax), -rtg.TIP_HALF, rtg.TIP_HALF)
        g[k] = np.linalg.norm(ball[k] - tip - s[:, None] * ax, axis=1) - (R_BALL + R_TIP)
    return g


def cache_stats():
    a = np.load(CACHE).astype(float)
    w = a[:, 16:19]
    p = np.c_[w[:, 2], -w[:, 0], -w[:, 1]]            # world (x,y,z) = (-y_p, -z_p, x_p)
    return p, a[:, :16]


def solve_seq(rt, kp_p, ball_p, ball_sim, ok):
    T = len(kp_p)
    Q = np.full((T, 16), np.nan)
    E = np.full((T, 4), np.nan)
    tips = np.full((T, 4, 3), np.nan)
    tg = np.full((T, 4, 3), np.nan)
    prev = None
    for k in range(T):
        if not ok[k]:
            prev = None
            continue
        q, info = rt.solve(kp_p[k], ball_p[k], q_prev=prev, ball_sim=ball_sim[k])
        Q[k] = q
        E[k] = [info["tip_err"][f] for f in FINGERS]
        tips[k] = rt.fk.tips(q)
        tg[k] = [info["targets"][f] for f in FINGERS]
        prev = q
    return Q, E, tips, tg


def run(tid, C, rt, cache_med, prior_target, out=None, tag="v2"):
    out = out or OUT
    d = ex.prepare(tid, C, rt)
    t, kp_p, ball_p, ok = d["t"], d["kp_p"], d["ball_p"], d["hand_ok"].copy()
    ok &= np.all(np.isfinite(ball_p), 1) & np.all(np.isfinite(kp_p[:, [4, 8, 12, 16]]), (1, 2))
    T = len(t)
    b1 = rt.palm_scale * ball_p                         # v1 ball position
    win = max(3, int(round(SMOOTH_S / np.median(np.diff(t)))) | 1)
    # v1 solution for the before/after comparison (always the plain v1 mapping)
    Q1, E1, _, _ = solve_seq(rt if rt.contact_dist is None else rtg.Retargeter(), kp_p, ball_p, b1, ok)
    # start: put the take's median ball at the cache median
    delta = np.tile(cache_med - np.nanmedian(b1[ok], 0), (T, 1))
    for it in range(ITERS):
        bs = b1 + delta
        Q, E, tips, tg = solve_seq(rt, kp_p, ball_p, bs, ok)
        resid = np.nanmean(tips - tg, axis=1)             # mean fingertip miss -> shift the ball
        new = delta + resid
        yz_pull = prior_target[1:] - (b1[:, 1:] + new[:, 1:])
        new[:, 1:] += PRIOR_W / (4.0 + PRIOR_W) * yz_pull
        new[~ok] = np.nan
        new = rtg.smooth_nan(new, win)
        new = np.where(np.isfinite(new), new, np.nanmedian(new[ok], 0))
        new[:, 0] = np.clip(b1[:, 0] + new[:, 0], X_MIN, X_MAX) - b1[:, 0]
        delta = np.where(np.isfinite(b1), new, delta)
    bs = b1 + delta
    Q, E, tips, tg = solve_seq(rt, kp_p, ball_p, bs, ok)
    Qf, quat, valid = ex.finalize(t, Q.copy(), E, d["quat"], d["hand_ok"])
    valid &= ok
    if rt.w_refine is not None:
        # v3: the joint low-pass moves contact fingertips into or off the ball, so every valid
        # frame is solved once more with the full objective, pulled toward its low-passed joints
        for k in np.flatnonzero(valid):
            Qf[k], info = rt.solve(kp_p[k], ball_p[k], q_prev=Qf[k], ball_sim=bs[k], w_smooth=rt.w_refine)
            E[k] = [info["tip_err"][f] for f in FINGERS]
        # the refined fingertips must still meet the export rule (no second low-pass here)
        valid &= np.nanmax(np.nan_to_num(E, nan=1.0), 1) < ex.MAX_TIP_ERR
    ball_pos = np.where(np.isfinite(bs), bs, np.nan)
    out.mkdir(exist_ok=True)
    np.savez(out / f"{tid}.npz", t=t, q=Qf, ball_pos=ball_pos, ball_quat=quat, valid=valid)
    (out / "aux").mkdir(exist_ok=True)
    gap = tip_gaps(rt, Qf, ball_pos)
    np.savez(out / "aux" / f"{tid}_aux.npz", delta=delta, ball_v1=b1, tip_err_v1=E1, q_v1=Q1, tip_gap=gap,
             **{f"tip_err_{tag}": E})
    v = valid
    at_lim = lambda Qx: ((np.abs(Qx - LOWER) < 1e-3) | (np.abs(Qx - UPPER) < 1e-3))
    rec = takes_index()[tid]
    pct = lambda x: [[round(float(u), 4) for u in r] for r in np.percentile(x, [5, 50, 95], axis=0)]
    gv = 1000 * gap[v]
    return {
        "take_id": tid, "code": rec["code"], "frames": T, "valid_fraction": round(float(v.mean()), 3),
        "delta_median_m": [round(float(u), 4) for u in np.median(delta[v], 0)] if v.any() else None,
        "delta_range_m": [round(float(u), 4) for u in (np.max(delta[v], 0) - np.min(delta[v], 0))] if v.any() else None,
        "delta_norm_median_m": round(float(np.median(np.linalg.norm(delta[v], axis=1))), 4) if v.any() else None,
        "tip_err_mm_v1": [round(float(u), 1) for u in 1000 * np.nanmedian(E1[v], 0)] if v.any() else None,
        f"tip_err_mm_{tag}": [round(float(u), 1) for u in 1000 * np.nanmedian(E[v], 0)] if v.any() else None,
        # fingertip capsule to ball surface, negative = overlap (ff, mf, rf, th)
        "tip_gap_mm_median": [round(float(u), 1) for u in np.nanmedian(gv, 0)] if v.any() else None,
        "deepest_tip_overlap_mm_p50_p95": [round(float(u), 1) for u in np.nanpercentile(-gv.min(1), [50, 95])] if v.any() else None,
        "at_limit_v1": dict(any=round(float(at_lim(Q1[v]).mean()), 3), ffj0=round(float(at_lim(Q1[v])[:, 0].mean()), 3),
                            thj0=round(float(at_lim(Q1[v])[:, 12].mean()), 3)) if v.any() else None,
        f"at_limit_{tag}": dict(any=round(float(at_lim(Qf[v]).mean()), 3), ffj0=round(float(at_lim(Qf[v])[:, 0].mean()), 3),
                                thj0=round(float(at_lim(Qf[v])[:, 12].mean()), 3)) if v.any() else None,
        "ball_palm_p5_50_95_v1": pct(b1[v]) if v.any() else None,
        f"ball_palm_p5_50_95_{tag}": pct(ball_pos[v]) if v.any() else None,
        "source_clips": {c: x["name"] for c, x in rec["cams"].items()}}


def main(rt=None, out=None, version="retarget_v2", method=None, extra=None, argv=None):
    """rt, out, version let retarget_v3.py reuse this driver; the defaults reproduce v2."""
    out = out or OUT
    tag = version.split("_")[-1]
    rep = {r["take"]: r for r in json.loads((W / "ball3d" / "report.json").read_text(encoding="utf-8"))}
    idx = takes_index()
    tids = (sys.argv[1:] if argv is None else argv) or sorted(
        p.stem for p in (W / "hand3d").glob("*.npz") if p.stem in idx and idx[p.stem]["code"] in ex.MOTION)
    tids = [t for t in tids if rep.get(t, {}).get("trusted")]
    cp, cq = cache_stats()
    cache_med = np.median(cp, 0)
    prior = np.array([cache_med[0], 0.01, 0.01])
    Rc4, c4info = ex.c4_reference()
    C = Rc4 @ ex.M_PW
    rt = rt or rtg.Retargeter()
    rows = []
    for tid in tids:
        r = run(tid, C, rt, cache_med, prior, out, tag)
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    man = out / "manifest.json"
    old = {r["take_id"]: r for r in json.loads(man.read_text(encoding="utf-8"))["takes"]} if man.exists() else {}
    old.update({r["take_id"]: r for r in rows})
    man.write_text(json.dumps(dict(
        format="human_video_il/資料格式規格.md", version=version, joint_order=JOINT_NAMES,
        method=method or __doc__.strip().splitlines()[0], x_bounds_m=[X_MIN, X_MAX], prior_yz_m=[0.01, 0.01],
        prior_weight=PRIOR_W, smooth_s=SMOOTH_S, iters=ITERS, **(extra or {}),
        cache=dict(file=str(CACHE), n=len(cp), palm_xyz_min=cp.min(0).round(4).tolist(),
                   palm_xyz_median=cache_med.round(4).tolist(), palm_xyz_max=cp.max(0).round(4).tolist()),
        c4_reference=c4info, takes=[old[k] for k in sorted(old)]), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

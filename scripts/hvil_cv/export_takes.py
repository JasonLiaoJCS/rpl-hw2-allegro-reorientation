"""Retarget each motion take's 3-D hand (work/hand3d) to Allegro and export per
human_video_il/資料格式規格.md:

  t (N,) s strictly increasing (cam1 clock of the take, ball_orient grid)
  q (N,16) rad, joint order ffj0-3, mfj0-3, rfj0-3, thj0-3
  ball_pos (N,3) m, sim-scale ball centre in the Allegro palm frame
  ball_quat (N,4) wxyz, active rotation ball-body -> Allegro palm frame
  valid (N,) bool

Palm frame: R_h(t) from the fitted hand (columns x_h, y_h, z_h = Allegro +X, +Y, +Z), the
palm landmarks low-passed over PALM_SMOOTH grid frames. Ball orientation:
  R_palm_ball = R_h^T . R_c1_map . C,   C = R_h(C4) . M_pw
with R_h(C4) the mean palm frame of take 06_C4_1 (ball still in the reference pose, map frame = I)
and M_pw = quat (0.5, -0.5, 0.5, -0.5), so C4 itself maps to the spec's neutral (0.5,-0.5,0.5,-0.5).

valid = hand fit valid (hand3d) & ball tracking ll > -0.45 (inside hand3d) & retargeted
fingertips within MAX_TIP_ERR of their targets.

Usage: python export_takes.py [TAKE ...]   (default: every motion take with work/hand3d/<take>.npz)
Writes human_video_il/takes/<take>.npz and takes/manifest.json.
"""
import json
import pathlib
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import retarget as rtg  # noqa: E402
from ball_rig import W  # noqa: E402
from hand3d import takes_index  # noqa: E402

TAKES = W.parent / "takes"
MOTION = ("A1", "A2", "A3", "A4", "A5", "B1", "B2", "D1", "D2", "D3", "D4", "E1", "E2", "E3", "E4", "F1")
PALM_SMOOTH = 3
Q_SMOOTH = 5            # grid frames (1/3 s at 15 Hz)
MAX_TIP_ERR = 0.03
M_PW = Rot.from_quat([-0.5, 0.5, -0.5, 0.5]).as_matrix()      # wxyz (0.5,-0.5,0.5,-0.5)


def mean_rotation(Rs):
    U, _, Vt = np.linalg.svd(np.mean(Rs, 0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def c4_reference():
    z = np.load(W / "hand3d" / "06_C4_1.npz")
    ok = np.isfinite(z["lm_px"]) & (z["lm_px"] < 30) & np.all(np.isfinite(z["R_h"]), (1, 2))
    Rs = []
    for kp in z["kp3d"][ok]:
        R, _ = rtg.human_palm_frame(kp)
        Rs.append(R)
    Rs = np.array(Rs)
    Rm = mean_rotation(Rs)
    spread = np.degrees(np.median([np.linalg.norm(Rot.from_matrix(Rm.T @ R).as_rotvec()) for R in Rs]))
    return Rm, dict(frames=int(ok.sum()), median_deviation_deg=round(float(spread), 2))


def prepare(tid, C, rt):
    """Human keypoints and ball in the (smoothed) human palm frame, palm rotation, hand validity and
    ball quaternion in the palm frame, for one take."""
    z = np.load(W / "hand3d" / f"{tid}.npz")
    t = z["t"].astype(float)
    kp = z["kp3d"].astype(float)
    ball = z["ball3d"].astype(float)
    T = len(t)
    palm = kp.copy()
    palm[:, [0, 5, 9, 17]] = rtg.smooth_nan(kp[:, [0, 5, 9, 17]], PALM_SMOOTH)
    kp_p = np.full((T, 21, 3), np.nan)
    ball_p = np.full((T, 3), np.nan)
    Rh = np.full((T, 3, 3), np.nan)
    for k in range(T):
        if np.all(np.isfinite(palm[k][[0, 5, 9, 17]])) and np.all(np.isfinite(ball[k])):
            R, o = rtg.human_palm_frame(palm[k], rt.palm_scale)
            Rh[k] = R
            kp_p[k] = rtg.to_frame(kp[k], R, o)
            ball_p[k] = rtg.to_frame(ball[k], R, o)
    hand_ok = z["valid"].astype(bool)
    quat = np.full((T, 4), np.nan)
    qc = z["quat_c1_wxyz"]
    for k in range(T):
        if np.all(np.isfinite(Rh[k])) and np.all(np.isfinite(qc[k])):
            Rcm = Rot.from_quat(np.r_[qc[k][1:], qc[k][0]]).as_matrix()
            Rpb = Rh[k].T @ Rcm @ C
            x, y, zq, w = Rot.from_matrix(Rpb).as_quat()
            q4 = np.array([w, x, y, zq])
            quat[k] = q4 if q4[0] >= 0 else -q4
    return dict(t=t, kp_p=kp_p, ball_p=ball_p, Rh=Rh, hand_ok=hand_ok, quat=quat)


def finalize(t, Q, E, quat, hand_ok):
    """Validity, joint low-pass inside valid runs, quaternion hemisphere continuity."""
    T = len(t)
    valid = hand_ok & np.all(np.isfinite(Q), 1) & np.all(np.isfinite(quat), 1) & (np.nanmax(np.nan_to_num(E, nan=1.0), 1) < MAX_TIP_ERR)
    # low-pass the joint angles inside valid runs (fit jitter, not hand motion, dominates 15 Hz steps)
    Qs = np.where(valid[:, None], Q, np.nan)
    Q = np.where(valid[:, None], np.clip(rtg.smooth_nan(Qs, Q_SMOOTH), rtg.LOWER, rtg.UPPER), Q)
    # keep hemisphere continuity for the quaternion sequence (same rotation, smoother for slerp)
    for k in range(1, T):
        if np.all(np.isfinite(quat[k])) and np.all(np.isfinite(quat[k - 1])) and quat[k] @ quat[k - 1] < 0:
            quat[k] = -quat[k]
    assert np.all(np.diff(t) > 0)
    return Q, quat, valid


def export(tid, C, rt):
    d = prepare(tid, C, rt)
    t, hand_ok = d["t"], d["hand_ok"]
    T = len(t)
    Q, E, B = rt.solve_sequence(d["kp_p"], d["ball_p"], hand_ok)
    Q, quat, valid = finalize(t, Q, E, d["quat"], hand_ok)
    TAKES.mkdir(exist_ok=True)
    np.savez(TAKES / f"{tid}.npz", t=t, q=Q, ball_pos=B, ball_quat=quat, valid=valid)
    lim_lo = np.all(Q[valid] >= rtg.LOWER - 1e-6) if valid.any() else True
    lim_hi = np.all(Q[valid] <= rtg.UPPER + 1e-6) if valid.any() else True
    rec = takes_index()[tid]
    return dict(take_id=tid, code=rec["code"], frames=T, valid_fraction=round(float(valid.mean()), 3),
                hand_valid_fraction=round(float(hand_ok.mean()), 3),
                tip_err_mm_median=[round(float(v), 1) for v in 1000 * np.nanmedian(E[valid], 0)] if valid.any() else None,
                ball_pos_median_m=[round(float(v), 4) for v in np.nanmedian(B[valid], 0)] if valid.any() else None,
                q_within_limits=bool(lim_lo and lim_hi),
                rate_hz=round(float(1 / np.median(np.diff(t))), 2),
                source_clips={c: v["name"] for c, v in rec["cams"].items()})


def main():
    rep = {r["take"]: r for r in json.loads((W / "ball3d" / "report.json").read_text(encoding="utf-8"))}
    idx = takes_index()
    tids = sys.argv[1:] or sorted(p.stem for p in (W / "hand3d").glob("*.npz")
                                  if p.stem in idx and idx[p.stem]["code"] in MOTION)
    tids = [t for t in tids if rep.get(t, {}).get("trusted")]
    Rc4, c4info = c4_reference()
    C = Rc4 @ M_PW
    rt = rtg.Retargeter()
    rows = []
    for tid in tids:
        r = export(tid, C, rt)
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    man = TAKES / "manifest.json"
    old = {r["take_id"]: r for r in json.loads(man.read_text(encoding="utf-8"))["takes"]} if man.exists() else {}
    old.update({r["take_id"]: r for r in rows})
    man.write_text(json.dumps(dict(
        format="human_video_il/資料格式規格.md", joint_order=rtg.JOINT_NAMES if hasattr(rtg, "JOINT_NAMES") else None,
        c4_reference=c4info, palm_smooth_frames=PALM_SMOOTH, q_smooth_frames=Q_SMOOTH, max_tip_err_m=MAX_TIP_ERR,
        takes=[old[k] for k in sorted(old)]), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

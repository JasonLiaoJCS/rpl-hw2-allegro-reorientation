"""Retarget human 3-D hand keypoints + ball centre to the 16 Allegro joint angles.

Frames
------
Allegro `palm` body frame (all outputs): +X out of the palm face (up when palm-up), +Y toward the
index finger, +Z along the fingers; origin = MJCF palm body origin, which lies on the finger-base
line (middle finger base at z = +0.0007 m, its MCP-like flexion joint mfj1 at z = +0.0171 m) and
1.1 cm under the palm face (palm collision box spans x in [-0.0297, +0.0111], z in [-0.095, 0]).

Human palm frame (`human_palm_frame`), built from MediaPipe landmark order
(0 wrist, 5 index MCP, 9 middle MCP, 17 pinky MCP):
    z_h = unit(MCP9 - wrist)                                 fingers direction  -> Allegro +Z
    y_h = unit((MCP5 - MCP17) - ((MCP5 - MCP17).z_h) z_h)    toward index side  -> Allegro +Y
    x_h = y_h x z_h                                          out of palm face   -> Allegro +X
    origin_h = MCP9 - z_h * 0.0171 / palm_scale              so MCP9 lands on the mfj1 axis
For a right hand x_h points out of the palm (checked: right hand palm-up, fingers forward, index
on the right -> x_h up). With the wrist red dots (inner wrist crease, radial and ulnar, 3.0 cm
apart; forearm dot ~8 cm proximal) a second, marker-only frame is available
(`dot_palm_frame`): y_d = unit(radial - ulnar), z_d = unit(crease_mid - forearm) made orthogonal
to y_d, x_d = y_d x z_d, origin at the crease middle. It measures the forearm rather than the
metacarpals, so it is used to check/fix scale (3.0 cm baseline) and as a fallback when the
MCP landmarks are missing; when both exist the landmark frame is preferred for retargeting.

Objective (per finger, independent; 4 joints each; solved by a bounded Levenberg-Marquardt)
------------------------------------------------------------------------------------------
    w_pos   * (tip_allegro(q) - tip_target)                tip_target = ball_sim + ball_scale * (tip_h - ball_h)
  + w_dir   * (link_dir(q)    - phalanx_dir_h)   for proximal, medial, distal links (thumb: medial, distal)
  + w_prior * (q[1:4] - flexion_h)                         human MCP/PIP/DIP flexion (fingers), MCP/IP (thumb)
  + w_j0    * q[0]  (fingers only)                         j0 is a roll about the straight finger: regularise
  + w_smooth* (q - q_prev)
  subject to the MJCF joint limits; warm start from the previous frame.
ball_sim = palm_scale * ball_h (both in palm frames). Defaults: ball_scale = palm_scale = 8/7
(sim ball 8 cm / tennis ball 7 cm).

Human -> Allegro finger map: thumb -> th, index -> ff, middle -> mf, ring -> rf (pinky dropped).
Joint signs: flexion j1..j3 (and thj0, thj2, thj3) positive moves the tip toward +X / across the
palm; verified by `python retarget.py selftest`.
"""
import argparse
import json
import time

import numpy as np

from allegro_fk import FINGERS, JOINT_NAMES, LOWER, UPPER, AllegroFK

HUMAN_CHAINS = {"th": (1, 2, 3, 4), "ff": (5, 6, 7, 8), "mf": (9, 10, 11, 12), "rf": (13, 14, 15, 16)}
TIP_IDX = {f: c[-1] for f, c in HUMAN_CHAINS.items()}
MFJ1_Z = 0.0171       # Allegro middle MCP-like joint height above the palm origin along +Z
SCALE_BALL = 0.080 / 0.070
TIP_HALF = np.array([0.010, 0.010, 0.010, 0.008])   # fingertip capsule half-lengths (ff, mf, rf, th), MJCF


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 1e-12, n, np.nan)


def human_palm_frame(kp, palm_scale=SCALE_BALL):
    """kp (21,3) in any metric frame -> (R, o): columns of R are x_h, y_h, z_h; p_palm = R.T @ (p - o)."""
    z = _unit(kp[9] - kp[0])
    a = kp[5] - kp[17]
    y = _unit(a - (a @ z) * z)
    x = np.cross(y, z)
    o = kp[9] - z * MFJ1_Z / palm_scale
    return np.stack([x, y, z], 1), o


def dot_palm_frame(radial, ulnar, forearm):
    """Marker-only frame from the wrist-crease dots and the forearm dot (see module doc)."""
    y = _unit(radial - ulnar)
    mid = 0.5 * (radial + ulnar)
    a = mid - forearm
    z = _unit(a - (a @ y) * y)
    x = np.cross(y, z)
    return np.stack([x, y, z], 1), mid


def to_frame(p, R, o):
    return (np.asarray(p) - o) @ R


def signed_angle(u, v, axis):
    """Angle from u to v (rad), sign from (u x v).axis."""
    u, v = _unit(u), _unit(v)
    ang = np.arccos(np.clip(np.sum(u * v, -1), -1, 1))
    return np.where(np.sum(np.cross(u, v) * axis, -1) < 0, -ang, ang)


def human_flexion(kp_palm):
    """Human joint flexion (rad, positive toward the palm) in Allegro-joint terms.

    Returns dict finger -> array(4) with NaN where there is no human counterpart:
      ff/mf/rf: [nan, MCP, PIP, DIP]; th: [nan, nan, MCP, IP]."""
    out = {}
    X, Y, Z = np.eye(3)
    for f in ("ff", "mf", "rf"):
        m, p, d, t = (kp_palm[i] for i in HUMAN_CHAINS[f])
        v1, v2, v3 = p - m, d - p, t - d
        mcp = np.sign(v1 @ X) * np.arccos(np.clip(_unit(v1) @ Z, -1, 1))
        out[f] = np.array([np.nan, mcp, signed_angle(v1, v2, Y), signed_angle(v2, v3, Y)])
    c, m, ip, t = (kp_palm[i] for i in HUMAN_CHAINS["th"])
    v1, v2, v3 = m - c, ip - m, t - ip
    ang = lambda a, b: np.arccos(np.clip(_unit(a) @ _unit(b), -1, 1))
    out["th"] = np.array([np.nan, np.nan, ang(v1, v2), ang(v2, v3)])
    return out


def phalanx_dirs(kp_palm):
    """Unit phalanx directions matched to Allegro link z-axes: fingers (prox, med, dist), thumb (med, dist)."""
    out = {}
    for f, ch in HUMAN_CHAINS.items():
        pts = kp_palm[list(ch)]
        d = _unit(np.diff(pts, axis=0))
        out[f] = d if f != "th" else d[1:]
    return out


class Retargeter:
    def __init__(self, fk=None, w_pos=1.0, w_dir=0.02, w_prior=0.005, w_j0=0.003, w_smooth=0.01,
                 ball_scale=SCALE_BALL, palm_scale=SCALE_BALL, iters=40, tol=1e-6,
                 contact_dist=None, human_touch=0.038, w_pen=0.0, w_refine=None):
        """contact_dist, human_touch, w_pen (all off by default = retarget v1/v2) switch on the
        contact-preserving mapping of retarget v3:
          - a human tip landmark at `human_touch` from the ball centre (the hand fit's contact
            distance) maps to an Allegro tip-capsule centre at `contact_dist` from the sim ball
            centre along the same direction; any gap beyond contact is scaled by ball_scale;
          - w_pen > 0 adds a one-sided term that keeps each fingertip capsule (segment of
            half-length TIP_HALF along the distal z-axis) at least `contact_dist` from the ball;
          - w_refine (used by the retarget_v2 driver) is the weight toward the low-passed joint
            angles in a final per-frame solve, so the low-pass cannot undo the contacts."""
        self.fk = fk or AllegroFK()
        self.w = dict(pos=w_pos, dir=w_dir, prior=w_prior, j0=w_j0, smooth=w_smooth, pen=w_pen)
        self.ball_scale, self.palm_scale = ball_scale, palm_scale
        self.contact_dist, self.human_touch, self.w_refine = contact_dist, human_touch, w_refine
        self.iters, self.tol = iters, tol
        self.lo, self.hi = LOWER.reshape(4, 4), UPPER.reshape(4, 4)
        # constants of the 4 chains stacked as (finger, link, ...): fixed offset, fixed rotation,
        # joint axis, Rodrigues matrices K and K^2 of the axis, tip point in the last link
        ch = [self.fk.chains[f] for f in FINGERS]
        self.POS = np.array([[l["pos"] for l in c["links"]] for c in ch])
        self.RF = np.array([[l["R"] for l in c["links"]] for c in ch])
        self.AX = np.array([[l["axis"] for l in c["links"]] for c in ch])
        sk = lambda a: np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        self.K = np.array([[sk(l["axis"]) for l in c["links"]] for c in ch])
        self.K2 = self.K @ self.K
        self.TIP = np.array([c["tip"] for c in ch])
        # direction term on link z-axes 1..3 (thumb: 2, 3); j0 roll regulariser on fingers only
        self.dir_mask = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1], [0, 1, 1]], float)
        self.j0_mask = np.array([1, 1, 1, 0], float)
        self.below = np.tril(np.ones((4, 4)))     # [k, j] = 1 if joint j moves link k

    def kin(self, Q):
        """Batched FK of the 4 fingers. Q (4,4) -> tip (4,3), joint origins (4,4,3),
        joint axes (4,4,3), link rotations (4,4,3,3); all in the palm frame."""
        R = np.broadcast_to(np.eye(3), (4, 3, 3))
        p = np.zeros((4, 3))
        O = np.empty((4, 4, 3))
        A = np.empty((4, 4, 3))
        RL = np.empty((4, 4, 3, 3))
        s, c = np.sin(Q), 1.0 - np.cos(Q)
        for k in range(4):
            p = p + np.einsum("fij,fj->fi", R, self.POS[:, k])
            R = R @ self.RF[:, k]
            O[:, k] = p
            A[:, k] = np.einsum("fij,fj->fi", R, self.AX[:, k])
            R = R + s[:, k, None, None] * (R @ self.K[:, k]) + c[:, k, None, None] * (R @ self.K2[:, k])
            RL[:, k] = R
        return p + np.einsum("fij,fj->fi", R, self.TIP), O, A, RL

    def _residual(self, Q, sp):
        """Stacked residuals (4, 22) and Jacobians (4, 22, 4) of the four finger objectives
        (slot 21 is the no-penetration term, zero unless w_pen > 0)."""
        tip, O, A, RL = self.kin(Q)
        w = self.w
        r = np.zeros((4, 22))
        J = np.zeros((4, 22, 4))
        r[:, :3] = w["pos"] * (tip - sp["tgt"])
        J[:, :3] = w["pos"] * np.cross(A, tip[:, None] - O).transpose(0, 2, 1)
        for k in (1, 2, 3):
            zk = RL[:, k, :, 2]
            wd = sp["wdir"][:, k - 1, None]
            r[:, 3 * k:3 * k + 3] = wd * (zk - sp["dirs"][:, k - 1])
            J[:, 3 * k:3 * k + 3] = wd[..., None] * (np.cross(A, zk[:, None]) * self.below[k][None, :, None]).transpose(0, 2, 1)
        r[:, 12:16] = sp["wprior"] * (Q - sp["prior"])
        J[:, 12:16] = sp["wprior"][:, :, None] * np.eye(4)
        r[:, 16] = sp["wj0"] * Q[:, 0]
        J[:, 16, 0] = sp["wj0"]
        r[:, 17:21] = sp["wsm"] * (Q - sp["qprev"])
        J[:, 17:21] = sp["wsm"] * np.eye(4)
        if sp["wpen"]:
            # closest point of the tip capsule's axis segment to the ball centre; at the optimum
            # the distance does not change with the segment parameter, so it is held fixed
            ax = RL[:, 3, :, 2]
            s = np.clip(np.einsum("fi,fi->f", sp["ball"] - tip, ax), -TIP_HALF, TIP_HALF)
            cp = tip + s[:, None] * ax
            v = cp - sp["ball"]
            dist = np.maximum(np.linalg.norm(v, axis=1), 1e-9)
            act = dist < sp["dmin"]
            r[:, 21] = sp["wpen"] * np.where(act, sp["dmin"] - dist, 0.0)
            dcp = np.cross(A, cp[:, None] - O)                     # (finger, joint, 3)
            J[:, 21] = -sp["wpen"] * act[:, None] * np.einsum("fjk,fk->fj", dcp, v / dist[:, None])
        return r, J

    def solve_fingers(self, tgt, dirs=None, prior=None, qprev=None, q0=None, ball=None, w_smooth=None):
        """Bounded Levenberg-Marquardt, the 4 fingers in lockstep (independent problems).

        tgt (4,3) tip targets; dirs (4,3,3) link-direction targets for links 1..3 (NaN = unused);
        prior (4,4) joint priors (NaN = unused); qprev (4,4) or None; q0 (4,4) or None;
        ball (3,) sim ball centre, used only by the no-penetration term (w_pen > 0);
        w_smooth overrides the weight of the pull toward qprev for this call."""
        w = self.w
        dirs = np.full((4, 3, 3), np.nan) if dirs is None else np.asarray(dirs, float)
        prior = np.full((4, 4), np.nan) if prior is None else np.asarray(prior, float)
        dok = np.all(np.isfinite(dirs), -1) * self.dir_mask
        pen = w["pen"] if ball is not None and self.contact_dist is not None else 0.0
        sp = dict(tgt=np.asarray(tgt, float), dirs=np.nan_to_num(dirs), wdir=w["dir"] * dok,
                  prior=np.nan_to_num(prior), wprior=w["prior"] * np.isfinite(prior),
                  wj0=w["j0"] * self.j0_mask,
                  qprev=np.zeros((4, 4)) if qprev is None else np.asarray(qprev, float),
                  wsm=0.0 if qprev is None else (w["smooth"] if w_smooth is None else w_smooth),
                  wpen=pen, dmin=self.contact_dist, ball=None if ball is None else np.asarray(ball, float))
        lo, hi = self.lo, self.hi
        Q = np.clip(0.5 * (lo + hi) if q0 is None else np.asarray(q0, float), lo, hi)
        r, J = self._residual(Q, sp)
        cost = np.einsum("fi,fi->f", r, r)
        lam = np.full(4, 1e-4)
        active = np.ones(4, bool)
        eye = np.eye(4)
        for it in range(self.iters):
            g = np.einsum("fij,fi->fj", J, r)
            H = np.einsum("fij,fik->fjk", J, J)
            fixed = ((Q <= lo + 1e-9) & (g > 0)) | ((Q >= hi - 1e-9) & (g < 0))
            g = np.where(fixed, 0.0, g)
            H = np.where(fixed[:, :, None] | fixed[:, None, :], 0.0, H) + fixed[:, :, None] * eye
            Hd = H + lam[:, None, None] * (H * eye + 1e-9 * eye)
            dq = -np.linalg.solve(Hd, g[..., None])[..., 0]
            dq[~active] = 0.0
            Qn = np.clip(Q + dq, lo, hi)
            rn, Jn = self._residual(Qn, sp)
            cn = np.einsum("fi,fi->f", rn, rn)
            acc = (cn < cost) & active
            step = np.abs(Qn - Q).max(1)
            rel = (cost - cn) / np.maximum(cost, 1e-30)
            Q[acc], r[acc], J[acc] = Qn[acc], rn[acc], Jn[acc]
            cost = np.where(acc, cn, cost)
            lam = np.where(acc, np.maximum(lam / 3, 1e-9), lam * 5)
            done = (acc & ((step < self.tol) | (rel < 1e-10))) | (lam > 1e6) | (fixed.all(1))
            active &= ~done
            if not active.any():
                break
        return Q, cost, it + 1

    # ----- one frame ------------------------------------------------------------------
    def targets(self, kp_palm, ball_h, ball_sim=None):
        """Tip targets (dict finger -> (3,)) and the sim ball centre, all in the Allegro palm frame."""
        if ball_sim is None:
            ball_sim = self.palm_scale * np.asarray(ball_h)
        if self.contact_dist is None:
            return {f: ball_sim + self.ball_scale * (kp_palm[TIP_IDX[f]] - ball_h) for f in FINGERS}, ball_sim
        out = {}
        for f in FINGERS:
            d = kp_palm[TIP_IDX[f]] - ball_h
            n = np.linalg.norm(d)
            out[f] = ball_sim + d / n * (self.contact_dist + self.ball_scale * max(n - self.human_touch, 0.0))
        return out, ball_sim

    def solve(self, kp_palm, ball_h, q_prev=None, q_init=None, ball_sim=None, use_dir=True, use_prior=True,
              w_smooth=None):
        """kp_palm (21,3) human keypoints in the human palm frame (Allegro-aligned axes, metres);
        ball_h (3,) human ball centre in the same frame. Returns q (16,), info dict."""
        tg, ball_sim = self.targets(kp_palm, ball_h, ball_sim)
        dirs = np.full((4, 3, 3), np.nan)
        if use_dir:
            pd = phalanx_dirs(kp_palm)
            for i, f in enumerate(FINGERS):
                dirs[i, 3 - len(pd[f]):] = pd[f]
        prior = None
        if use_prior:
            fl = human_flexion(kp_palm)
            prior = np.array([fl[f] for f in FINGERS])
        qp = None if q_prev is None else np.asarray(q_prev, float).reshape(4, 4)
        q0 = np.asarray(q_init, float).reshape(4, 4) if q_init is not None else qp
        Q, cost, nit = self.solve_fingers(np.array([tg[f] for f in FINGERS]), dirs, prior, qp, q0, ball=ball_sim,
                                          w_smooth=w_smooth)
        q = Q.reshape(16)
        tips = self.fk.tips(q)
        err = {f: float(np.linalg.norm(tips[i] - tg[f])) for i, f in enumerate(FINGERS)}
        return q, dict(tip_err=err, ball_sim=ball_sim, targets=tg, cost=dict(zip(FINGERS, cost)), iters=nit)

    def solve_sequence(self, kp_palm_seq, ball_h_seq, valid=None, q_start=None):
        """Retarget a (T,21,3) sequence; invalid/NaN frames keep q = NaN and break warm start."""
        T = len(kp_palm_seq)
        Q = np.full((T, 16), np.nan)
        E = np.full((T, 4), np.nan)
        B = np.full((T, 3), np.nan)
        prev = q_start
        for t in range(T):
            ok = (valid is None or valid[t])
            need = [0, 5, 9, 17] + [TIP_IDX[f] for f in FINGERS]
            ok = ok and np.all(np.isfinite(kp_palm_seq[t][need])) and np.all(np.isfinite(ball_h_seq[t]))
            if not ok:
                prev = None
                continue
            q, info = self.solve(kp_palm_seq[t], ball_h_seq[t], q_prev=prev)
            Q[t], E[t], B[t] = q, [info["tip_err"][f] for f in FINGERS], info["ball_sim"]
            prev = q
        return Q, E, B


def smooth_nan(x, win):
    """Centred moving average along axis 0 that ignores NaN (window `win`, odd)."""
    if win <= 1:
        return x
    m = np.isfinite(x)
    v = np.where(m, x, 0.0)
    k = np.ones(win)
    num = np.apply_along_axis(lambda a: np.convolve(a, k, "same"), 0, v)
    den = np.apply_along_axis(lambda a: np.convolve(a, k, "same"), 0, m.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(m, num / den, np.nan)


def retarget_world(kp_world_seq, ball_world_seq, valid=None, retargeter=None, palm_smooth=1):
    """Convenience: keypoints/ball in any metric frame (e.g. triangulated, camera or world).
    Builds the human palm frame per frame (from wrist, MCP5, MCP9, MCP17, optionally low-passed
    over `palm_smooth` frames: the palm moves slowly, the fingers do not), then retargets.
    Returns q (T,16), tip err (T,4), ball_pos in the Allegro palm frame (T,3) at sim scale."""
    rt = retargeter or Retargeter()
    kp_world_seq = np.asarray(kp_world_seq, float)
    T = len(kp_world_seq)
    palm = kp_world_seq.copy()
    palm[:, [0, 5, 9, 17]] = smooth_nan(kp_world_seq[:, [0, 5, 9, 17]], palm_smooth)
    kp_p = np.full((T, 21, 3), np.nan)
    ball_p = np.full((T, 3), np.nan)
    for t in range(T):
        if np.all(np.isfinite(palm[t][[0, 5, 9, 17]])):
            R, o = human_palm_frame(palm[t], rt.palm_scale)
            kp_p[t] = to_frame(kp_world_seq[t], R, o)
            ball_p[t] = to_frame(ball_world_seq[t], R, o)
    return rt.solve_sequence(kp_p, ball_p, valid)


# ------------------------------------------------------------------------------------
# synthetic validation
# ------------------------------------------------------------------------------------
def pseudo_human(fk, q, ball_sim, shrink=1 / SCALE_BALL):
    """21x3 'human' keypoints made from Allegro joint origins (palm frame), shrunk about the
    origin by `shrink` (a smaller human hand), and the matching human ball centre."""
    kp = np.zeros((21, 3))
    for i, f in enumerate(FINGERS):
        tip, O, A, R, P = fk.finger(f, q[4 * i:4 * i + 4], with_frames=True)
        ch = HUMAN_CHAINS[f]
        kp[list(ch)] = P[1:]               # j1, j2, j3 origins and the tip
    # pinky = ring mirrored a further finger-spacing toward -Y; wrist on the palm's centre line
    kp[17:21] = kp[13:17] + np.array([0, -0.0435, 0])
    kp[0] = (0.0, 0.0, -0.095)
    # the landmark frame needs MCP5-MCP17 parallel to +Y: use the j1 origins at their q=0 places
    return kp * shrink, np.asarray(ball_sim) * shrink


def random_rigid(rng):
    A = rng.normal(size=(3, 3))
    Q, Rr = np.linalg.qr(A)
    Q *= np.sign(np.diag(Rr))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q, rng.normal(scale=0.3, size=3)


def selftest(n=500, seed=0, out=None):
    rng = np.random.default_rng(seed)
    fk = AllegroFK()
    rep = {}
    # 1. sign conventions
    q0 = np.clip(np.zeros(16), LOWER, UPPER)
    base = fk.tips(q0)
    signs = {}
    for j, name in enumerate(JOINT_NAMES):
        q = q0.copy()
        q[j] += 0.2
        d = fk.tips(q)[j // 4] - base[j // 4]
        signs[name] = [round(float(v), 4) for v in d]
    flex_ok = all(signs[f"{f}j{k}"][0] > 0 for f in ("ff", "mf", "rf") for k in (1, 2, 3))
    th_ok = signs["thj0"][0] > 0
    symm = np.allclose(fk.tips(q0)[0] * [1, -1, 1], fk.tips(q0)[2], atol=1e-6)
    rep["signs_tip_delta_for_+0.2rad"] = signs
    rep["flexion_moves_tip_toward_+X_palm"] = bool(flex_ok)
    rep["thj0_moves_thumb_tip_toward_+X"] = bool(th_ok)
    rep["index_ring_mirror_symmetric_about_Y"] = bool(symm)
    # human flexion extractor on pseudo-human keypoints must give back j1..j3 (fingers)
    ball_sim = np.array([0.13, 0.01, 0.01])
    errs = []
    for _ in range(200):
        q = rng.uniform(LOWER, UPPER)
        kp, _ = pseudo_human(fk, q, ball_sim)
        fl = human_flexion(kp)
        for i, f in enumerate(("ff", "mf", "rf")):
            errs.append(np.abs(fl[f][1:] - q[4 * i + 1:4 * i + 4]))
    errs = np.array(errs)
    rep["flexion_extractor_abs_err_rad_mean_max(j1,j2,j3)"] = [errs.mean(0).round(4).tolist(), errs.max(0).round(4).tolist()]

    # 2. random poses, solve from a neutral start
    def run(cfg, noise_tip=0.0, n=n, sequence=False, fixed_cam=False, palm_smooth=1):
        rt = Retargeter(**cfg)
        jerr, terr, times = [], [], []
        qs = rng.uniform(LOWER, UPPER, size=(n, 16))
        if sequence:      # smooth random walk inside the limits
            qs = np.empty((n, 16))
            q = 0.5 * (LOWER + UPPER)
            v = np.zeros(16)
            for t in range(n):
                v = 0.9 * v + rng.normal(scale=0.01, size=16)
                q = np.clip(q + v, LOWER, UPPER)
                v = np.where((q <= LOWER) | (q >= UPPER), -v, v)
                qs[t] = q
        if fixed_cam:     # hand static in one camera frame, whole sequence through retarget_world
            Rw, tw = random_rigid(rng)
            KP, BW = [], []
            for t in range(n):
                kp, ball_h = pseudo_human(fk, qs[t], ball_sim)
                KP.append(kp @ Rw.T + tw + rng.normal(scale=noise_tip, size=(21, 3)) if noise_tip else kp @ Rw.T + tw)
                BW.append(ball_h @ Rw.T + tw)
            t0 = time.perf_counter()
            Qh, _, _ = retarget_world(np.array(KP), np.array(BW), retargeter=rt, palm_smooth=palm_smooth)
            times = [(time.perf_counter() - t0) / n]
            terr = [np.linalg.norm(fk.tips(Qh[t]) - fk.tips(qs[t]), axis=1) for t in range(n)]
            jerr = list(np.abs(Qh - qs))
        prev = None
        for t in range(n if not fixed_cam else 0):
            q = qs[t]
            kp, ball_h = pseudo_human(fk, q, ball_sim)
            Rw, tw = random_rigid(rng)          # put the hand in an arbitrary 'camera' frame
            kpw, bw = kp @ Rw.T + tw, ball_h @ Rw.T + tw
            if noise_tip:
                kpw = kpw + rng.normal(scale=noise_tip, size=kpw.shape)
            R, o = human_palm_frame(kpw)
            kpp, bp = to_frame(kpw, R, o), to_frame(bw, R, o)
            t0 = time.perf_counter()
            qh, info = rt.solve(kpp, bp, q_prev=prev if sequence else None,
                                use_dir=cfg.get("w_dir", 0.02) > 0, use_prior=cfg.get("w_prior", 0.005) > 0)
            times.append(time.perf_counter() - t0)
            if sequence:
                prev = qh
            true_tips = fk.tips(q)
            terr.append(np.linalg.norm(fk.tips(qh) - true_tips, axis=1))
            jerr.append(np.abs(qh - q))
        jerr, terr = np.array(jerr), np.array(terr) * 1000
        jt = jerr.reshape(n, 4, 4)
        return dict(
            tip_err_mm=dict(mean=round(float(terr.mean()), 3), p95=round(float(np.percentile(terr, 95)), 3),
                            max=round(float(terr.max()), 3),
                            per_finger_mean=dict(zip(FINGERS, terr.mean(0).round(3).tolist()))),
            joint_err_rad=dict(mean=round(float(jerr.mean()), 4), median=round(float(np.median(jerr)), 4),
                               p95=round(float(np.percentile(jerr, 95)), 4),
                               per_joint_index_mean=jt.mean((0, 1)).round(4).tolist(),
                               fingers_j0_mean=round(float(jt[:, :3, 0].mean()), 4),
                               fingers_j1_3_mean=round(float(jt[:, :3, 1:].mean()), 4),
                               thumb_mean=round(float(jt[:, 3].mean()), 4)),
            ms_per_frame=dict(mean=round(1000 * float(np.mean(times)), 3), p95=round(1000 * float(np.percentile(times, 95)), 3)))

    exact = dict(w_smooth=0.0)
    rep["A_pos_only_cold"] = run(dict(w_dir=0.0, w_prior=0.0, w_j0=0.0, w_smooth=0.0))
    rep["B_pos_dir_prior_cold"] = run(exact)
    rep["C_full_sequence_warm"] = run(dict(), sequence=True)
    rep["D_full_sequence_warm_3mm_kp_noise"] = run(dict(), noise_tip=0.003, sequence=True)
    rep["E_full_random_cold_3mm_kp_noise"] = run(exact, noise_tip=0.003)
    rep["F_static_cam_sequence_3mm_noise_no_palm_smoothing"] = run(dict(), noise_tip=0.003, sequence=True, fixed_cam=True)
    rep["G_static_cam_sequence_3mm_noise_palm_smoothing_15"] = run(dict(), noise_tip=0.003, sequence=True, fixed_cam=True,
                                                                   palm_smooth=15)
    rep["note"] = ("noise = i.i.d. N(0, 3 mm) per axis on all 21 keypoints (mean 3-D norm 4.8 mm, x 8/7 at sim "
                   "scale = 5.5 mm before any palm-frame error); errors are against the noise-free truth")
    txt = "{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in rep.items()) + "\n}"
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(txt)
    print(txt)
    return rep


def retarget_file(src, dst, palm_smooth=9, max_tip_err=0.02):
    """Triangulated clip -> Allegro joint trajectory.

    src NPZ: t (T,), kp3d (T,21,3) metres in any metric frame (MediaPipe order), ball3d (T,3)
    same frame, optional valid (T,) bool. dst NPZ follows human_video_il/資料格式規格.md for
    t, q, ball_pos, valid; ball_quat is copied from src `ball_quat_palm` when present, else NaN
    (the ball orientation belongs to the ball tracker). Extra: tip_err (T,4) m, kp_palm (T,21,3)."""
    z = np.load(src)
    t, kp, ball = z["t"], z["kp3d"].astype(float), z["ball3d"].astype(float)
    valid = z["valid"].astype(bool) if "valid" in z else np.ones(len(t), bool)
    rt = Retargeter()
    Q, E, B = retarget_world(kp, ball, valid, rt, palm_smooth=palm_smooth)
    ok = valid & np.all(np.isfinite(Q), 1) & (np.nanmax(E, 1) < max_tip_err)
    quat = z["ball_quat_palm"] if "ball_quat_palm" in z else np.full((len(t), 4), np.nan)
    np.savez_compressed(dst, t=t, q=Q, ball_pos=B, ball_quat=quat, valid=ok, tip_err=E)
    print(f"{src} -> {dst}: {ok.mean():.1%} valid, median tip err {1000 * np.nanmedian(E):.1f} mm")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--n", type=int, default=500)
    s.add_argument("--out")
    c = sub.add_parser("clip", help="retarget a triangulated clip NPZ (see retarget_file)")
    c.add_argument("src")
    c.add_argument("dst")
    c.add_argument("--palm-smooth", type=int, default=9)
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest(a.n, out=a.out)
    else:
        retarget_file(a.src, a.dst, a.palm_smooth)


if __name__ == "__main__":
    main()

"""Robust 3-D hand per take: a person-specific articulated hand fitted to all three views.

Why a model fit: MediaPipe guesses hidden joints differently in each view, so direct
triangulation of the 21 landmarks disagrees by 10-55 px. What is physically reliable is
(a) the red nail dots (4: thumb, index, middle, ring), sharp ~2 px blobs, (b) landmarks that
are not behind/in front of the ball, (c) the ball itself (fingers cannot enter it) and
(d) the fact that bone lengths do not change.

Model (`Template`, built once from the empty-hand take 05_C3_1 triangulated in 3 views):
  palm points wrist(0), thumb CMC(1), MCP 5/9/13/17 rigid in the human palm frame
  (retarget.human_palm_frame: +x out of the palm, +y index side, +z fingers);
  fingers: MCP abduction + MCP/PIP/DIP flexion, fixed bone lengths;
  thumb: 3-DoF CMC rotation + MCP/IP flexion;
  nail dots: fixed offsets in each distal phalanx frame; wrist-crease dots: fixed palm points.
  27 parameters per frame: palm rotation (incremental rotation vector) + translation + 21 angles.

Per grid frame (ball_orient's grid, cam1 frames), two robust least-squares passes (Huber):
  pass 1: 2-D landmark reprojection and independently triangulated 3-D nails (x3000 per metre).
  Landmark residuals inside the ball's image disc are weighted x0.15, the wrist x0.5, and
  all main-camera landmark residuals x0.5.
  pass 2: retain the first pass's terms and add matched 2-D nails (x1.5); their fingertip and
  preceding-joint landmark weights are additionally multiplied by 0.3 in that view.
  Both passes use a soft ball-penetration penalty (distance targets 35 mm at the wrist,
  38 mm at the fingertips and 40 mm elsewhere), bone-direction priors and temporal smoothness.
  Wrist-crease dots are used in offset calibration and scale checks, outside these residuals.

Calibration of the dot offsets: `python hand3d.py offsets TAKE...` fits with default offsets,
triangulates the assigned nail/crease dots independently (>=2 views) and stores their median
position in the distal-phalanx / palm frame (work/hand3d/template.json).

Output work/hand3d/<take>.npz (cam1 frame, metres): t, frame_cam1, kp3d (T,21,3), nails (T,4,3),
crease (T,2,3), R_h (T,3,3) palm frame columns, theta (T,27), lm_px (median landmark residual),
dot_px (median dot residual), n_dots, pen_mm (max penetration), tip_ball_mm (T,5),
nail_tri (T,4,3) independent nail triangulation, nail_tri_px, ball3d, quat_c1_wxyz, ll, valid.

Usage: python hand3d.py template | offsets TAKE... | run [--workers 3] [TAKE...] | report
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from timebase import TakeClock  # noqa: E402
from ball_rig import load_calib, undistort, W  # noqa: E402
import retarget as rtg  # noqa: E402

OUT = W / "hand3d"
TPL = OUT / "template.json"
CAMS = ("cam1", "cam2", "cam3")
BALL_R = 0.035
FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
THUMB = (1, 2, 3, 4)
NAIL_TIPS = (4, 8, 12, 16)                     # thumb, index, middle, ring carry nail dots
PALM_IDX = (0, 1, 5, 9, 13, 17)
BONES = [(1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12),
         (13, 14), (14, 15), (15, 16), (17, 18), (18, 19), (19, 20)]
MOTION = ("A1", "A2", "A3", "A4", "A5", "B1", "B2", "D1", "D2", "D3", "D4", "E1", "E2", "E3", "E4", "F1", "C4")
# minimum distance of each landmark to the ball centre (m)
DMIN = np.full(21, 0.040)
DMIN[[4, 8, 12, 16, 20]] = 0.038
DMIN[0] = 0.035


def takes_index():
    return {t["take_id"]: t for t in json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]}


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rotvec_mat(v):
    a = float(np.sqrt(v @ v))
    if a < 1e-12:
        return np.eye(3)
    return rodrigues(v / a, a)


def joint_cols(j):
    """Parameter columns (beyond the 6 pose ones) that move landmark j."""
    for n, ch in enumerate(FINGERS.values()):
        if j in ch[1:]:
            return list(range(6 + 4 * n, 10 + 4 * n))
    if j in THUMB[1:]:
        return list(range(22, 27))
    return []


def rodrigues(axis, a):
    """Rotation matrix about unit `axis` by angle a."""
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


# ------------------------------------------------------------------------------------------
# template
# ------------------------------------------------------------------------------------------
class Template:
    def __init__(self, d):
        self.d = d
        self.palm = {int(k): np.array(v) for k, v in d["palm"].items()}
        self.L = {tuple(map(int, k.split("-"))): v for k, v in d["bone_len"].items()}
        self.rest = {k: np.array(v) for k, v in d["rest_dir"].items()}
        self.thumb_B = np.array(d["thumb_frame"])            # columns x_t, y_t, z_t (palm frame)
        self.nail_off = np.array(d["nail_offset"])           # (4,3) in distal frame (x dorsal-, y, z along bone)
        self.crease = np.array(d["crease"])                  # (2,3) palm frame: radial, ulnar

    def fk(self, ang):
        """ang (21,): 4 fingers x (abd, f1, f2, f3), thumb (rv 3, f_mcp, f_ip).
        Returns kp (21,3), nails (4,3), crease (2,3) in the palm frame."""
        kp = np.zeros((21, 3))
        for i in PALM_IDX:
            kp[i] = self.palm[i]
        nails = np.zeros((4, 3))
        X = np.array([1.0, 0, 0])
        for n, (name, ch) in enumerate(FINGERS.items()):
            a, f1, f2, f3 = ang[4 * n:4 * n + 4]
            z = self.rest[name]
            y = np.cross(z, X)
            Ra = rodrigues(X, a)
            p = kp[ch[0]]
            s = 0.0
            for k, f in enumerate((f1, f2, f3)):
                s += f
                d = Ra @ (np.sin(s) * X + np.cos(s) * z)
                p = p + self.L[(ch[k], ch[k + 1])] * d
                kp[ch[k + 1]] = p
            if name != "pinky":
                xd = Ra @ (np.cos(s) * X - np.sin(s) * z)      # palmar normal of the distal phalanx
                o = self.nail_off[n + 1]
                nails[n + 1] = p + o[0] * xd + o[1] * (Ra @ y) + o[2] * d
        rv, fm, fi = ang[16:19], ang[19], ang[20]
        Rt = self.thumb_B @ rotvec_mat(rv)
        p = kp[1]
        for k, s in enumerate((0.0, fm, fm + fi)):
            d = Rt @ np.array([np.sin(s), 0, np.cos(s)])
            p = p + self.L[(THUMB[k], THUMB[k + 1])] * d
            kp[THUMB[k + 1]] = p
        s = fm + fi
        xd = Rt @ np.array([np.cos(s), 0, -np.sin(s)])
        o = self.nail_off[0]
        nails[0] = p + o[0] * xd + o[1] * Rt[:, 1] + o[2] * d
        return kp, nails, self.crease.copy()

    def distal_frame(self, ang, kp):
        """For each nail finger: (origin=tip, axes x_palmar, y, z_bone) used to express dots."""
        out = []
        X = np.array([1.0, 0, 0])
        rv, fm, fi = ang[16:19], ang[19], ang[20]
        Rt = self.thumb_B @ Rot.from_rotvec(rv).as_matrix()
        s = fm + fi
        out.append((kp[4], np.c_[Rt @ [np.cos(s), 0, -np.sin(s)], Rt[:, 1], Rt @ [np.sin(s), 0, np.cos(s)]]))
        for n, name in enumerate(("index", "middle", "ring")):
            a, f1, f2, f3 = ang[4 * n:4 * n + 4]
            z = self.rest[name]
            Ra = rodrigues(X, a)
            s = f1 + f2 + f3
            out.append((kp[FINGERS[name][3]], np.c_[Ra @ (np.cos(s) * X - np.sin(s) * z), Ra @ np.cross(z, X),
                                                    Ra @ (np.sin(s) * X + np.cos(s) * z)]))
        return out


LO = np.r_[[-0.45, -0.5, -0.2, -0.4] * 4, [-1.6, -1.6, -1.6], -0.5, -0.6]
HI = np.r_[[0.45, 1.75, 1.95, 1.7] * 4, [1.6, 1.6, 1.6], 1.4, 1.6]


def triangulate(obs, P):
    """obs: dict cam -> (2,) normalised point; P: dict cam -> (R, t). DLT."""
    A = []
    for c, uv in obs.items():
        R, t = P[c]
        Pm = np.c_[R, t]
        A += [uv[0] * Pm[2] - Pm[0], uv[1] * Pm[2] - Pm[1]]
    _, _, Vt = np.linalg.svd(np.array(A))
    x = Vt[-1]
    return x[:3] / x[3]


def build_template(tid="05_C3_1", rig_take="06_C4_1"):
    """Triangulate the open, unoccluded hand of C3 in three views and take medians."""
    calib = load_calib()
    b3 = np.load(W / "ball3d" / f"{rig_take}.npz")
    P = {"cam1": (np.eye(3), np.zeros(3)), "cam2": (b3["R2"], b3["t2"]), "cam3": (b3["R3"], b3["t3"])}
    rec = takes_index()[tid]
    ck = TakeClock(W, tid)
    H = {c: np.load(W / "hands2d" / c / (pathlib.Path(rec["cams"][c]["name"]).stem + ".npz")) for c in CAMS}
    X3, errs = [], []
    for f1 in range(300, len(H["cam1"]["t"]) - 60, 5):
        obs = {}
        for c in CAMS:
            fi = f1 if c == "cam1" else ck.frame_at(c, ck.time_of("cam1", f1))
            if not np.isfinite(fi):
                continue
            i = int(round(fi))
            if i < len(H[c]["det"]) and H[c]["plausible"][i]:
                obs[c] = undistort(calib[c], H[c]["kp"][i].astype(float))
        if len(obs) < 3:
            continue
        X = np.array([triangulate({c: obs[c][j] for c in obs}, P) for j in range(21)])
        e = max(np.median(np.hypot(*((X @ P[c][0].T + P[c][1])[:, :2] / (X @ P[c][0].T + P[c][1])[:, 2:]
                                       - obs[c]).T)) * calib[c]["K"][0, 0] for c in obs)
        X3.append(X)
        errs.append(e)
    X3, errs = np.array(X3), np.array(errs)
    X3 = X3[errs < np.percentile(errs, 60)]
    loc = []
    for X in X3:
        R, o = rtg.human_palm_frame(X)
        loc.append(rtg.to_frame(X, R, o))
    loc = np.array(loc)
    med = np.median(loc, 0)
    bl = {f"{a}-{b}": float(np.median(np.linalg.norm(X3[:, b] - X3[:, a], axis=1))) for a, b in BONES}
    rest = {}
    for name, ch in FINGERS.items():
        d = np.median(_unit(loc[:, ch[1]] - loc[:, ch[0]]), 0)
        d[0] = 0.0                                             # in the palm plane
        rest[name] = _unit(d).tolist()
    zt = _unit(np.median(_unit(loc[:, 2] - loc[:, 1]), 0))
    xt = _unit(np.array([1.0, 0, 0]) - zt[0] * zt)
    yt = np.cross(zt, xt)
    d = dict(source=f"{tid} triangulated in 3 views with the {rig_take} rig; {len(X3)} frames",
             palm={str(i): med[i].tolist() for i in PALM_IDX}, bone_len=bl, rest_dir=rest,
             thumb_frame=np.c_[xt, yt, zt].tolist(),
             nail_offset=[[-0.005, 0.0, -0.007]] * 4,       # dorsal 5 mm, 7 mm back from the tip landmark
             crease=[[0.012, 0.015, -0.005 + med[0][2]], [0.012, -0.015, -0.005 + med[0][2]]],
             wrist_to_mid_tip_m=float(np.linalg.norm(med[9] - med[0]) + sum(bl[k] for k in ("9-10", "10-11", "11-12"))))
    OUT.mkdir(exist_ok=True)
    TPL.write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(json.dumps({k: d[k] for k in ("source", "bone_len", "wrist_to_mid_tip_m")}, indent=1))
    return d


# ------------------------------------------------------------------------------------------
# per-take data
# ------------------------------------------------------------------------------------------
class TakeData:
    def __init__(self, tid):
        self.tid = tid
        self.calib = load_calib()
        b3 = np.load(W / "ball3d" / f"{tid}.npz")
        self.trusted = bool(b3["trusted"])
        self.P = {"cam1": (np.eye(3), np.zeros(3)), "cam2": (b3["R2"], b3["t2"]), "cam3": (b3["R3"], b3["t3"])}
        self.f = {c: self.calib[c]["K"][0, 0] for c in CAMS}
        self.shift = {"cam1": 0.0, "cam2": float(b3["sync_shift_cam2"]), "cam3": float(b3["sync_shift_cam3"])}
        rec = takes_index()[tid]
        self.rec = rec
        self.clock = TakeClock(W, tid)
        self.H = {c: dict(np.load(W / "hands2d" / c / (pathlib.Path(rec["cams"][c]["name"]).stem + ".npz")))
                  for c in CAMS}
        ori = np.load(W / "ball_orient" / f"{tid}.npz")
        self.ori = {k: ori[k] for k in ori.files}
        self.f1 = ori["frame_cam1"].astype(float)
        bf, bx = b3["frame_cam1"], b3["X_cam1"]
        ok = np.all(np.isfinite(bx), 1)
        self.ball = np.stack([np.interp(self.f1, bf[ok], bx[ok, j], left=np.nan, right=np.nan) for j in range(3)], 1)
        near = np.array([np.min(np.abs(bf[ok] - x)) if ok.any() else np.inf for x in self.f1])
        self.ball[near > 4] = np.nan                         # no ball within 4 cam1 frames

    def views(self, k):
        """Observations of grid frame k: dict cam -> dict(kp, w, dots, world, ball_px)."""
        out = {}
        t1 = self.clock.time_of("cam1", self.f1[k])
        for c in CAMS:
            fi = self.f1[k] if c == "cam1" else self.clock.frame_at(c, t1 + self.shift[c])
            if not np.isfinite(fi):
                continue
            h = self.H[c]
            n = len(h["det"])
            i0 = int(np.floor(fi))
            a = fi - i0
            if i0 < 0 or i0 >= n:
                continue
            i1 = min(i0 + 1, n - 1)
            ok0, ok1 = h["plausible"][i0], h["plausible"][i1]
            if ok0 and ok1:
                kp = (1 - a) * h["kp"][i0] + a * h["kp"][i1]
                wl = h["kp_world"][i0 if a < 0.5 else i1]
                inb = h["in_ball"][i0] | h["in_ball"][i1]
            elif ok0 or ok1:
                j = i0 if ok0 else i1
                if abs(fi - j) > 0.75:
                    kp = None
                else:
                    kp, wl, inb = h["kp"][j], h["kp_world"][j], h["in_ball"][j]
            else:
                kp = None
            j = int(round(fi))
            j = min(max(j, 0), n - 1)
            dots = h["dots"][j]
            dots = dots[np.isfinite(dots[:, 0])]
            ball_r = h["ball_r"][j]
            v = dict(dots=undistort(self.calib[c], dots[:, :2].astype(float)) if len(dots) else np.zeros((0, 2)),
                     ball_r_n=(ball_r / self.f[c]) if np.isfinite(ball_r) else 0.05)
            if kp is not None:
                w = np.ones(21)
                w[inb.astype(bool)] = 0.15
                w[0] = 0.5
                if c == "cam1":
                    w *= 0.5
                v.update(kp=undistort(self.calib[c], kp.astype(float)), w=w, world=wl.astype(float))
            out[c] = v
        return out


# ------------------------------------------------------------------------------------------
# fitter
# ------------------------------------------------------------------------------------------
class Fitter:
    W_N3D, W_DOT, W_PEN, W_MP = 3000.0, 1.5, 20000.0, 8.0
    W_SM_ROT, W_SM_T, W_SM_ANG = 60.0, 1500.0, 12.0
    HUBER = 8.0

    def __init__(self, tpl, td):
        self.tpl, self.td = tpl, td

    def pose(self, x, Rref):
        R = rotvec_mat(x[:3]) @ Rref
        kp, nails, cr = self.tpl.fk(x[6:])
        return R, kp @ R.T + x[3:6], nails @ R.T + x[3:6], cr @ R.T + x[3:6]

    def proj(self, c, X):
        R, t = self.td.P[c]
        Y = X @ R.T + t
        return Y[:, :2] / Y[:, 2:3]

    def residual(self, x, Rref, V, ball, prev, mp_dirs, nail3d, wlm, dots2d):
        R, kp, nails, cr = self.pose(x, Rref)
        out = []
        for c, v in V.items():
            f = self.td.f[c]
            if "kp" in v:
                e = (self.proj(c, kp) - v["kp"]) * f * (v["w"] * wlm[c])[:, None]
                out.append(e.ravel())
            for n, uv in dots2d.get(c, {}).items():
                out.append((self.proj(c, nails[n:n + 1])[0] - uv) * f * self.W_DOT)
        if nail3d is not None:
            m = np.all(np.isfinite(nail3d), 1)
            out.append((self.W_N3D * (nails[m] - nail3d[m])).ravel())
        if ball is not None:
            d = np.linalg.norm(kp - ball, axis=1)
            out.append(self.W_PEN * np.maximum(0.0, DMIN - d))
        if mp_dirs is not None:
            loc = (kp - x[3:6]) @ R
            md = _unit(np.array([loc[b] - loc[a] for a, b in BONES]))
            out.append((self.W_MP * (md - mp_dirs)).ravel())
        if prev is not None:
            out.append(self.W_SM_ROT * Rot.from_matrix(R @ prev[0].T).as_rotvec())
            out.append(self.W_SM_T * (x[3:6] - prev[1]))
            out.append(self.W_SM_ANG * (x[6:] - prev[2]))
        return np.concatenate(out)

    def sparsity(self, V, ball, prev, mp_dirs, nail3d, wlm, dots2d):
        """Jacobian sparsity in the same row order as `residual` (pose columns touch everything)."""
        rows = []

        def add(cols, n=1):
            for _ in range(n):
                r = np.zeros(27, bool)
                r[cols] = True
                rows.append(r)
        pose = list(range(6))
        for c, v in V.items():
            if "kp" in v:
                for j in range(21):
                    add(pose + joint_cols(j), 2)
            for n in dots2d.get(c, {}):
                add(pose + joint_cols(NAIL_TIPS[n]), 2)
        if nail3d is not None:
            for n in np.flatnonzero(np.all(np.isfinite(nail3d), 1)):
                add(pose + joint_cols(NAIL_TIPS[n]), 3)
        if ball is not None:
            for j in range(21):
                add(pose + joint_cols(j))
        if mp_dirs is not None:
            for a, b in BONES:
                add(joint_cols(b), 3)
        if prev is not None:
            add([0, 1, 2], 3)
            add([3, 4, 5], 3)
            for i in range(21):
                add([6 + i])
        return np.array(rows)

    def grouped_jac(self, S):
        """Forward-difference Jacobian that perturbs non-overlapping columns together (CPR grouping)."""
        groups, used = [], np.zeros(S.shape[1], bool)
        for j in range(S.shape[1]):
            if used[j]:
                continue
            g, rows = [j], S[:, j].copy()
            used[j] = True
            for k in range(j + 1, S.shape[1]):
                if not used[k] and not np.any(rows & S[:, k]):
                    g.append(k)
                    rows |= S[:, k]
                    used[k] = True
            groups.append(g)

        def jac(x, *args):
            r0 = self.residual(x, *args)
            J = np.zeros((len(r0), len(x)))
            for g in groups:
                h = 1e-6 * np.maximum(1.0, np.abs(x[g]))
                xp = x.copy()
                xp[g] += h
                d = self.residual(xp, *args) - r0
                for c, hc in zip(g, h):
                    J[S[:, c], c] = d[S[:, c]] / hc
            return J
        return jac

    @staticmethod
    def mp_dirs(V):
        """Average MediaPipe world bone directions in the palm frame (cam3 1, cam2/cam1 0.5)."""
        acc, wsum = np.zeros((len(BONES), 3)), 0.0
        for c, v in V.items():
            if "world" not in v or not np.all(np.isfinite(v["world"])):
                continue
            R, o = rtg.human_palm_frame(v["world"])
            loc = rtg.to_frame(v["world"], R, o)
            w = 1.0 if c == "cam3" else 0.5
            acc += w * _unit(np.array([loc[b] - loc[a] for a, b in BONES]))
            wsum += w
        return _unit(acc / wsum) if wsum else None

    def single_view_dots(self, x, Rref, V, nobs3d):
        """Match remaining blobs greedily by combined distance to landmark and predicted nail.

        Without landmarks the predicted nail supplies both distances. The cutoff on the combined
        score is 0.6 ball radii. Blobs already used by a 3-D nail keep that identity.
        """
        _, kp, nails, _ = self.pose(x, Rref)
        out = {}
        for c, v in V.items():
            D = v["dots"]
            if not len(D):
                continue
            a = dict(nobs3d.get(c, {}))
            taken = [tuple(uv) for uv in a.values()]
            ref = v["kp"][list(NAIL_TIPS)] if "kp" in v else self.proj(c, nails)
            pred = self.proj(c, nails)
            dist = np.linalg.norm(ref[:, None] - D[None], axis=2) + 0.5 * np.linalg.norm(pred[:, None] - D[None], axis=2)
            for flat in np.argsort(dist, axis=None):
                n, di = np.unravel_index(flat, dist.shape)
                if dist[n, di] > 0.6 * v["ball_r_n"]:
                    break
                if n in a or tuple(D[di]) in taken:
                    continue
                a[int(n)] = D[di]
                taken.append(tuple(D[di]))
            if a:
                out[c] = a
        return out

    def init_pose(self, V):
        """Rigid palm pose from triangulated palm landmarks (cam2/cam3[/cam1])."""
        cams = [c for c in V if "kp" in V[c]]
        if len([c for c in cams if c != "cam1"]) < 2 and len(cams) < 2:
            return None
        X = np.array([triangulate({c: V[c]["kp"][j] for c in cams}, self.td.P) for j in PALM_IDX])
        M = np.array([self.tpl.palm[i] for i in PALM_IDX])
        ca, cb = M.mean(0), X.mean(0)
        U, _, Vt = np.linalg.svd((M - ca).T @ (X - cb))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        ang = np.r_[[0.0, 0.5, 0.5, 0.3] * 4, [0.0, 0.0, 0.0], 0.3, 0.3]
        return R, np.r_[np.zeros(3), cb - R @ ca, ang]

    def fit_frame(self, V, ball, prev):
        """prev: (R, T, ang) of the previous good frame or None. Returns dict or None."""
        if len([c for c in V if "kp" in V[c]]) < 2:
            return None
        mpd = self.mp_dirs(V)
        if prev is None:
            ini = self.init_pose(V)
            if ini is None:
                return None
            Rref, x0 = ini
        else:
            Rref, x0 = prev[0], np.r_[np.zeros(3), prev[1], prev[2]]
        lo = np.r_[[-np.pi] * 3, [-5] * 3, LO]
        hi = np.r_[[np.pi] * 3, [5] * 3, HI]
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        nail3d, nerr, nobs = nail_dots_3d(self.td, V, ball)
        kw = dict(bounds=(lo, hi), loss="huber", f_scale=self.HUBER, x_scale="jac", ftol=1e-4, xtol=1e-5,
                  gtol=1e-6, tr_solver="exact")
        # pass 1: landmarks + 3-D nails; pass 2: add single-view nail dots identified per view
        wl1 = {c: np.ones(21) for c in V}
        args = (Rref, V, ball, prev, mpd, nail3d, wl1, {})
        s = least_squares(self.residual, x0, jac=self.grouped_jac(self.sparsity(*args[1:])), args=args,
                          max_nfev=50 if prev is not None else 150, **kw)
        dots2d = self.single_view_dots(s.x, Rref, V, nobs)
        wl2 = {c: np.ones(21) for c in V}
        for c, dn in dots2d.items():
            for n in dn:
                wl2[c][[NAIL_TIPS[n], NAIL_TIPS[n] - 1]] = 0.3   # the nail dot locates this fingertip
        args = (Rref, V, ball, prev, mpd, nail3d, wl2, dots2d)
        s = least_squares(self.residual, s.x, jac=self.grouped_jac(self.sparsity(*args[1:])), args=args,
                          max_nfev=40, **kw)
        nobs = dots2d
        R, kp, nails, cr = self.pose(s.x, Rref)
        lm, dot = [], []
        for c, v in V.items():
            if "kp" in v and c != "cam1":
                e = np.hypot(*((self.proj(c, kp) - v["kp"]) * self.td.f[c]).T)
                lm += list(e[v["w"] >= 0.5])
            for n, uv in nobs.get(c, {}).items():
                dot.append(np.hypot(*((self.proj(c, nails[n:n + 1])[0] - uv) * self.td.f[c])))
        pen = float(np.max(DMIN - np.linalg.norm(kp - ball, axis=1))) if ball is not None else np.nan
        return dict(R=R, T=s.x[3:6], ang=s.x[6:], kp=kp, nails=nails, crease=cr, nail3d=nail3d, nail_err=nerr,
                    nobs=nobs,
                    lm_px=float(np.median(lm)) if lm else np.nan, dot_px=float(np.median(dot)) if dot else np.nan,
                    n_dots=len(dot), pen_mm=1000 * pen, cost=float(s.cost))


def _reproj_err(td, X, obs):
    e = []
    for c, uv in obs.items():
        R, t = td.P[c]
        Y = R @ X + t
        e.append(np.hypot(*((Y[:2] / Y[2] - uv) * td.f[c])))
    return max(e)


def nail_dots_3d(td, V, ball, epi_px=4.0, third_px=6.0):
    """Model-free 3-D nail dots. Identity per view = blobs within 0.5 ball radii of that finger's
    MediaPipe tip landmark; cam1 (usually no landmarks) only as a verifying third view. A
    candidate is a 2-view DLT with reprojection <= epi_px, extended by any third view blob
    within third_px. Best per nail = most views, then smallest error; blobs are used once.
    Returns X (4,3), err px (4,), obs {cam: {nail: uv}}."""
    cands = []
    for n, j in enumerate(NAIL_TIPS):
        cv = {}
        for c, v in V.items():
            if "kp" in v and c != "cam1" and len(v["dots"]):
                d = np.linalg.norm(v["dots"] - v["kp"][j], axis=1)
                idx = np.flatnonzero(d < 0.5 * v["ball_r_n"])
                if len(idx):
                    cv[c] = idx
        cams = sorted(cv)
        for a in range(len(cams)):
            for b in range(a + 1, len(cams)):
                c1, c2 = cams[a], cams[b]
                for i1 in cv[c1]:
                    for i2 in cv[c2]:
                        obs = {c1: V[c1]["dots"][i1], c2: V[c2]["dots"][i2]}
                        ids = {c1: int(i1), c2: int(i2)}
                        X = triangulate(obs, td.P)
                        if _reproj_err(td, X, obs) > epi_px:
                            continue
                        for c3, v3 in V.items():
                            if c3 in obs or not len(v3["dots"]):
                                continue
                            R, t = td.P[c3]
                            Y = R @ X + t
                            dd = np.linalg.norm(v3["dots"] - Y[:2] / Y[2], axis=1) * td.f[c3]
                            if dd.min() < third_px:
                                obs[c3], ids[c3] = v3["dots"][int(np.argmin(dd))], int(np.argmin(dd))
                        X = triangulate(obs, td.P)
                        e = _reproj_err(td, X, obs)
                        if e > third_px or (ball is not None and np.linalg.norm(X - ball) < 0.033):
                            continue
                        cands.append((-len(obs), e, n, X, obs, ids))
    cands.sort(key=lambda r: (r[0], r[1]))
    X = np.full((4, 3), np.nan)
    E = np.full(4, np.nan)
    out, used = {}, set()
    for nv, e, n, x, obs, ids in cands:
        if np.isfinite(E[n]) or any((c, i) in used for c, i in ids.items()):
            continue
        X[n], E[n] = x, e
        for c, i in ids.items():
            used.add((c, i))
            out.setdefault(c, {})[n] = obs[c]
    return X, E, out


def run_take(tid, tpl=None, verbose=True):
    tpl = tpl or Template(json.loads(TPL.read_text(encoding="utf-8")))
    td = TakeData(tid)
    ft = Fitter(tpl, td)
    T = len(td.f1)
    res = dict(kp3d=np.full((T, 21, 3), np.nan), nails=np.full((T, 4, 3), np.nan), crease=np.full((T, 2, 3), np.nan),
               R_h=np.full((T, 3, 3), np.nan), theta=np.full((T, 27), np.nan), lm_px=np.full(T, np.nan),
               dot_px=np.full(T, np.nan), n_dots=np.zeros(T, int), pen_mm=np.full(T, np.nan),
               nail_tri=np.full((T, 4, 3), np.nan), nail_tri_px=np.full((T, 4), np.nan),
               crease_tri_mm=np.full(T, np.nan))
    prev, t0 = None, time.time()
    for k in range(T):
        ball = td.ball[k] if np.all(np.isfinite(td.ball[k])) else None
        V = td.views(k)
        try:
            fit = ft.fit_frame(V, ball, prev)
        except (np.linalg.LinAlgError, ValueError):
            fit = None
        if fit is None:
            prev = None
            continue
        good = fit["lm_px"] < 25
        res["kp3d"][k], res["nails"][k], res["crease"][k], res["R_h"][k] = fit["kp"], fit["nails"], fit["crease"], fit["R"]
        res["theta"][k] = np.r_[Rot.from_matrix(fit["R"]).as_rotvec(), fit["T"], fit["ang"]]
        for key in ("lm_px", "dot_px", "n_dots", "pen_mm"):
            res[key][k] = fit[key]
        res["nail_tri"][k], res["nail_tri_px"][k] = fit["nail3d"], fit["nail_err"]
        C = crease_dots_3d(td, V, fit["kp"][0])
        if len(C) == 2:
            res["crease_tri_mm"][k] = 1000 * np.linalg.norm(C[0] - C[1])
        prev = (fit["R"], fit["T"], fit["ang"]) if good else None
    ll = td.ori["ll"]
    tipb = 1000 * np.linalg.norm(res["kp3d"][:, [4, 8, 12, 16, 20]] - td.ball[:, None], axis=2)
    valid = hand_valid(res["lm_px"], res["dot_px"], res["pen_mm"], td.ball, ll, td.trusted)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f"{tid}.npz", t=td.ori["t"], frame_cam1=td.f1, ball3d=td.ball,
                        quat_c1_wxyz=td.ori["quat_c1_wxyz"], ll=ll, valid=valid, tip_ball_mm=tipb, **res)
    s = summarize(tid)
    s["sec"] = round(time.time() - t0, 1)
    if verbose:
        print(json.dumps(s), flush=True)
    return s


def hand_valid(lm_px, dot_px, pen_mm, ball, ll, trusted, min_run=5):
    """Gross-failure test (MediaPipe's own view disagreement keeps lm_px at ~18 px even for good
    fits, so it is only used to reject outliers), then drop valid runs shorter than min_run."""
    v = (np.isfinite(lm_px) & (lm_px < 30) & (np.isnan(dot_px) | (dot_px < 45)) & (np.nan_to_num(pen_mm, nan=99) < 3)
         & np.all(np.isfinite(ball), 1) & (ll > -0.45) & bool(trusted))
    r = np.diff(np.r_[0, v.astype(int), 0])
    for a, b in zip(np.flatnonzero(r == 1), np.flatnonzero(r == -1)):
        if b - a < min_run:
            v[a:b] = False
    return v


def revalidate(tid):
    rep = {r["take"]: r for r in json.loads((W / "ball3d" / "report.json").read_text(encoding="utf-8"))}
    p = OUT / f"{tid}.npz"
    z = dict(np.load(p))
    z["valid"] = hand_valid(z["lm_px"], z["dot_px"], z["pen_mm"], z["ball3d"], z["ll"], rep[tid]["trusted"])
    np.savez_compressed(p, **z)


BL_KEYS = [(0, 9), (5, 17), (2, 3), (6, 7), (10, 11), (14, 15)]


def summarize(tid):
    z = np.load(OUT / f"{tid}.npz")
    v = z["valid"]
    fit = np.isfinite(z["lm_px"])
    kp = z["kp3d"][v]
    nd = np.linalg.norm(z["nails"] - z["nail_tri"], axis=2)[v] * 1000
    s = dict(take=tid, frames=int(len(v)), fitted=round(float(fit.mean()), 3), valid=round(float(v.mean()), 3),
             lm_px_med=round(float(np.nanmedian(z["lm_px"][v])), 1) if v.any() else None,
             dot_px_med=round(float(np.nanmedian(z["dot_px"][v])), 1) if v.any() else None,
             dots_per_frame=round(float(np.mean(z["n_dots"][v])), 1) if v.any() else None,
             nail_tri_px_med=round(float(np.nanmedian(z["nail_tri_px"][v])), 1) if v.any() else None,
             nail_model_vs_tri_mm=round(float(np.nanmedian(nd)), 1) if np.isfinite(nd).any() else None,
             tip_ball_mm_med=[round(float(np.nanmedian(z["tip_ball_mm"][v][:, i])), 1) for i in range(5)] if v.any() else None,
             tip_ball_mm_p5=[round(float(np.nanpercentile(z["tip_ball_mm"][v][:, i], 5)), 1) for i in range(5)] if v.any() else None,
             pen_mm_max=round(float(np.nanmax(z["pen_mm"][v])), 1) if v.any() else None)
    if v.any():
        L = np.array([np.linalg.norm(kp[:, b] - kp[:, a], axis=1) for a, b in BL_KEYS])
        s["bone_cv_max"] = round(float((L.std(1) / L.mean(1)).max()), 4)
        cr = np.linalg.norm(z["crease"][v][:, 0] - z["crease"][v][:, 1], axis=1)
        s["crease_model_mm"] = round(float(np.median(cr)) * 1000, 1)
        ct = z["crease_tri_mm"][v]
        s["crease_tri_mm_med"] = round(float(np.nanmedian(ct)), 1) if np.isfinite(ct).any() else None
        s["crease_tri_frac"] = round(float(np.isfinite(ct).mean()), 3)
    return s


# ------------------------------------------------------------------------------------------
# offsets of the nail / crease dots, from independent triangulation
# ------------------------------------------------------------------------------------------
def crease_dots_3d(td, V, wrist3d, epi_px=4.0, reach_m=0.04):
    """Wrist-crease dots: blobs near the projected model wrist in each view, matched across views
    by triangulation (<= epi_px), kept within reach_m of the wrist; the two nearest are returned
    (order: +y_h side first is decided by the caller). Returns (k,3) array, k <= 2."""
    pts = []
    cams = [c for c in V if len(V[c]["dots"])]
    near = {}
    for c in cams:
        R, t = td.P[c]
        Y = R @ wrist3d + t
        d = np.linalg.norm(V[c]["dots"] - Y[:2] / Y[2], axis=1)
        near[c] = np.flatnonzero(d < 1.2 * V[c]["ball_r_n"])
    used = set()
    for a in range(len(cams)):
        for b in range(a + 1, len(cams)):
            c1, c2 = cams[a], cams[b]
            for i1 in near[c1]:
                for i2 in near[c2]:
                    if (c1, i1) in used or (c2, i2) in used:
                        continue
                    obs = {c1: V[c1]["dots"][i1], c2: V[c2]["dots"][i2]}
                    X = triangulate(obs, td.P)
                    if _reproj_err(td, X, obs) <= epi_px and np.linalg.norm(X - wrist3d) < reach_m:
                        pts.append((np.linalg.norm(X - wrist3d), X))
                        used |= {(c1, i1), (c2, i2)}
    pts.sort(key=lambda r: r[0])
    return np.array([p for _, p in pts[:2]]).reshape(-1, 3)


def calibrate_offsets(tids, step=4):
    """Median nail-dot position in each distal-phalanx frame and crease-dot positions in the palm
    frame, from the model-free 3-D dots of frames with a good fit."""
    tpl_d = json.loads(TPL.read_text(encoding="utf-8"))
    tpl = Template(tpl_d)
    nail_loc, crease_loc, crease_d = [[] for _ in range(4)], [], []
    for tid in tids:
        td = TakeData(tid)
        ft = Fitter(tpl, td)
        prev = None
        for k in range(0, len(td.f1), step):
            ball = td.ball[k] if np.all(np.isfinite(td.ball[k])) else None
            V = td.views(k)
            fit = ft.fit_frame(V, ball, None)
            if fit is None or fit["lm_px"] > 20:
                continue
            loc_kp = (fit["kp"] - fit["T"]) @ fit["R"]
            frames = tpl.distal_frame(fit["ang"], loc_kp)
            for n in range(4):
                if np.isfinite(fit["nail_err"][n]) and fit["nail_err"][n] < 4:
                    p = (fit["nail3d"][n] - fit["T"]) @ fit["R"]
                    o, B = frames[n]
                    nail_loc[n].append((p - o) @ B)
            C = crease_dots_3d(td, V, fit["kp"][0])
            if len(C) == 2:
                c_loc = (C - fit["T"]) @ fit["R"]
                c_loc = c_loc[np.argsort(-c_loc[:, 1])]          # radial (+y, index side) first
                crease_loc.append(c_loc)
                crease_d.append(np.linalg.norm(C[0] - C[1]))
    nail = [np.median(np.array(l), 0).tolist() if len(l) > 20 else tpl_d["nail_offset"][n] for n, l in enumerate(nail_loc)]
    crease = np.median(np.array(crease_loc), 0).tolist() if len(crease_loc) > 20 else tpl_d["crease"]
    rep = dict(n_nail=[len(l) for l in nail_loc], n_crease=len(crease_loc),
               nail_offset_mm=(np.array(nail) * 1000).round(1).tolist(), crease_mm=(np.array(crease) * 1000).round(1).tolist(),
               nail_spread_mm=[(np.std(np.array(l), 0) * 1000).round(1).tolist() if len(l) else None for l in nail_loc],
               crease_pair_dist_mm=dict(median=round(1000 * float(np.median(crease_d)), 1) if crease_d else None,
                                        iqr=(np.percentile(crease_d, [25, 75]) * 1000).round(1).tolist() if crease_d else None))
    tpl_d["nail_offset"], tpl_d["crease"] = nail, crease
    tpl_d["offset_calibration"] = dict(takes=list(tids), **rep)
    TPL.write_text(json.dumps(tpl_d, indent=1), encoding="utf-8")
    print(json.dumps(rep))


def motion_takes():
    rep = {r["take"]: r for r in json.loads((W / "ball3d" / "report.json").read_text(encoding="utf-8"))}
    return [t["take_id"] for t in takes_index().values()
            if t["code"] in MOTION and rep.get(t["take_id"], {}).get("trusted")]


def _job(tid):
    import io
    import contextlib
    if not (W / "ball_orient" / f"{tid}.npz").exists():
        return dict(take=tid, status="no ball_orient yet")
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            return run_take(tid)
    except Exception as e:  # noqa: BLE001
        import traceback
        return dict(take=tid, status="error", err=traceback.format_exc()[-800:])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("template")
    o = sub.add_parser("offsets")
    o.add_argument("takes", nargs="+")
    r = sub.add_parser("run")
    r.add_argument("takes", nargs="*")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--force", action="store_true")
    sub.add_parser("report")
    sub.add_parser("revalidate")
    a = ap.parse_args()
    if a.cmd == "template":
        build_template()
    elif a.cmd == "offsets":
        calibrate_offsets(a.takes)
    elif a.cmd == "run":
        tids = a.takes or motion_takes()
        if not a.force:
            tids = [t for t in tids if not (OUT / f"{t}.npz").exists()
                    or (OUT / f"{t}.npz").stat().st_mtime < TPL.stat().st_mtime]
        if a.workers <= 1:
            for t in tids:
                print(json.dumps(_job(t)), flush=True)
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(a.workers) as ex:
                for f in as_completed([ex.submit(_job, t) for t in tids]):
                    print(json.dumps(f.result()), flush=True)
    elif a.cmd == "revalidate":
        for p in sorted(OUT.glob("*.npz")):
            revalidate(p.stem)
            print(json.dumps(summarize(p.stem)))
    else:
        rows = [summarize(p.stem) for p in sorted(OUT.glob("*.npz"))]
        (OUT / "report.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        for r_ in rows:
            print(json.dumps(r_))


if __name__ == "__main__":
    main()

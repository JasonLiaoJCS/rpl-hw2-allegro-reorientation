"""Ball orientation per take from the tape pattern (uses ball_pose.TapeMap / refine).

Frames: every `step`-th cam1 frame (default 3 -> ~20 Hz). For each, the three cameras' images at
the synchronised times are sampled inside the projected ball disc; skin and background are
ignored; blue/yellow labels are back-projected onto the triangulated sphere (ball3d).

Orientation is expressed in cam1 coordinates: R_c1_b maps ball-map frame -> cam1 frame.
The ball-map frame is defined by the C4 take: R_c1_b = I at C4 (ball "一" up, "十" toward cam1).

Modes:
  seed   TAKE   build the map from a static take with R = I (C4)
  grow   TAKE   global init + tracking, and add confident frames to the map (C1)
  track  TAKE   global init + tracking with the map fixed (motion takes)
"""
import json, pathlib, sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from timebase import TakeClock  # noqa: E402
from ball_pose import TapeMap, Cam, FrameObs, refine, pixel_labels, backproject_to_sphere  # noqa: E402
from ball_rig import load_calib, W, CAMS, BALL_R  # noqa: E402

MAP = W / "tape_map.npz"


class Reader:
    """Sequential frame access for one clip (no seeking)."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        self.i = -1
        self.img = None

    def get(self, idx):
        if idx is None or not np.isfinite(idx):
            return None
        idx = int(round(idx))
        if idx < self.i:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self.i = idx - 1
        while self.i < idx:
            ok = self.cap.grab()
            if not ok:
                return None
            self.i += 1
        ok, self.img = self.cap.retrieve()
        return self.img if ok else None


def take_rec(tid):
    takes = json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]
    return {t["take_id"]: t for t in takes}[tid]


def cams_for(tid, calib):
    b3 = np.load(W / "ball3d" / f"{tid}.npz")
    cams = {"cam1": Cam(calib["cam1"]["K"], calib["cam1"]["dist"], calib["cam1"]["R"], calib["cam1"]["t"])}
    cams["cam2"] = Cam(calib["cam2"]["K"], calib["cam2"]["dist"], b3["R2"], b3["t2"])
    cams["cam3"] = Cam(calib["cam3"]["K"], calib["cam3"]["dist"], b3["R3"], b3["t3"])
    return cams, b3


def projected_circle(cam, X):
    Y = cam.R @ X + cam.t
    uv, _ = cv2.projectPoints(X.reshape(1, 3), cv2.Rodrigues(cam.R)[0], cam.t, cam.K, cam.dist)
    r = cam.K[0, 0] * BALL_R / Y[2]
    return float(uv[0, 0, 0]), float(uv[0, 0, 1]), float(r)


def frames_obs(tid, calib, step=3, max_frames=None):
    """Yield (t, cam1_frame, FrameObs) for the take."""
    rec = take_rec(tid)
    cams, b3 = cams_for(tid, calib)
    clock = TakeClock(W, tid)
    readers = {c: Reader(rec["cams"][c]["file"]) for c in CAMS}
    f_all, X_all, nv = b3["frame_cam1"], b3["X_cam1"], b3["nviews"]
    shift = {"cam2": float(b3["sync_shift_cam2"]), "cam3": float(b3["sync_shift_cam3"])}
    stride = max(1, int(round(step / (f_all[1] - f_all[0])))) if len(f_all) > 1 else 1
    n = 0
    for k in range(0, len(f_all), stride):
        X = X_all[k]
        if nv[k] < 2 or not np.isfinite(X).all():
            continue
        f1 = f_all[k]
        t1 = clock.time_of("cam1", f1)
        imgs, circ, cl = [], [], []
        for c in CAMS:
            fi = f1 if c == "cam1" else clock.frame_at(c, t1 + shift[c])
            img = readers[c].get(fi)
            imgs.append(img)
            circ.append(projected_circle(cams[c], X) if img is not None else None)
            cl.append(cams[c])
        obs = FrameObs.build(cl, imgs, circ, X, BALL_R, step=3)
        yield t1, f1, obs
        n += 1
        if max_frames and n >= max_frames:
            break


def global_init(obs, tmap, n=30000, keep=8):
    Rs = Rot.random(n, random_state=0).as_matrix()
    sel = obs
    if len(obs.n) > 800:
        idx = np.random.default_rng(0).choice(len(obs.n), 800, replace=False)
        sel = FrameObs(obs.n[idx], obs.b[idx], obs.cam[idx])
    lls = []
    for chunk in np.array_split(np.arange(n), 30):
        dirs = np.einsum("pi,mij->mpj", sel.n, Rs[chunk])
        lp, lq = tmap.lookup(dirs)
        lls.append((sel.b * lp + (1 - sel.b) * lq).mean(1))
    ll = np.concatenate(lls)
    top = np.argsort(ll)[-keep:]
    best = max((refine(Rs[i], obs, tmap, max_step=0.3) for i in top), key=lambda r: r[1])
    second = np.sort(ll)[-2]
    return best[0], best[1], float(ll.max() - second)


def still_block(tid, tol_m=0.003, min_len=30):
    """cam1 frame range of the longest block where the ball centre stays within tol of its median."""
    b3 = np.load(W / "ball3d" / f"{tid}.npz")
    X, f = b3["X_cam1"], b3["frame_cam1"]
    ok = np.isfinite(X).all(1)
    best = (0, None)
    i = 0
    while i < len(X):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(X) and ok[j + 1] and np.linalg.norm(X[j + 1] - np.median(X[i:j + 2], 0)) < tol_m \
                and np.all(np.linalg.norm(X[i:j + 2] - np.median(X[i:j + 2], 0), axis=1) < tol_m):
            j += 1
        if j - i + 1 > best[0]:
            best = (j - i + 1, (f[i], f[j]))
        i = j + 1
    return best[1] if best[0] >= min_len else None


def run(mode, tid, step=3):
    calib = load_calib()
    tmap = TapeMap.load(MAP) if MAP.exists() and mode != "seed" else TapeMap(6000)
    R, out = None, []
    lost = 0
    block = still_block(tid) if mode == "seed" else None
    if mode == "seed":
        print(f"seed uses the still block cam1 frames {block}", flush=True)
    for t1, f1, obs in frames_obs(tid, calib, step=step):
        if mode == "seed" and (block is None or not (block[0] <= f1 <= block[1])):
            continue
        if len(obs.n) < 150:
            out.append((t1, f1, np.full(4, np.nan), np.nan, len(obs.n)))
            continue
        if mode == "seed":
            R, ll = np.eye(3), np.nan
            tmap.add(obs.n, obs.b)               # R = I: world normal == ball direction
        else:
            if R is None or lost >= 3:
                R, ll, margin = global_init(obs, tmap)
            else:
                R, ll = refine(R, obs, tmap)
            ok = ll > -0.45
            lost = 0 if ok else lost + 1
            if mode == "grow" and ok:
                tmap.add(obs.n @ R, obs.b)
        q = Rot.from_matrix(R).as_quat()      # x, y, z, w
        out.append((t1, f1, np.r_[q[3], q[:3]], ll, len(obs.n)))
    if mode in ("seed", "grow"):
        tmap.save(MAP)
    t = np.array([o[0] for o in out]); f = np.array([o[1] for o in out])
    q = np.array([o[2] for o in out]); ll = np.array([o[3] for o in out]); npix = np.array([o[4] for o in out])
    (W / "ball_orient").mkdir(exist_ok=True)
    np.savez(W / "ball_orient" / f"{tid}.npz", t=t, frame_cam1=f, quat_c1_wxyz=q, ll=ll, npix=npix)
    good = np.isfinite(ll)
    print(json.dumps(dict(mode=mode, take=tid, frames=len(out), ll_median=float(np.nanmedian(ll)) if good.any() else None,
                          ll_low_frac=float(np.mean(ll[good] < -0.45)) if good.any() else None,
                          map_coverage=tmap.coverage())), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], step=int(sys.argv[3]) if len(sys.argv) > 3 else 3)

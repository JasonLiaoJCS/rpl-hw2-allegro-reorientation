"""Demo video for one take: three synchronised views with the reconstructed ball and hand drawn on.

Each row = one camera. Left: the raw image (crop around the ball). Right: the same crop with
  - the ball's tape pattern re-drawn from the tape map at the tracked orientation (blue/yellow),
  - the 3-D hand skeleton projected back (green bones, magenta fingertips),
  - the ball outline (white).
A small 3-D inset (top view and side view, cam1 frame) shows the ball centre path and fingertips.

Usage: python demo_video.py TAKE OUT.mp4 [--start K --n N]
"""
import tempfile
import argparse, pathlib, sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ball_pose import TapeMap, pixel_labels, backproject_to_sphere  # noqa: E402
from ball_orient import take_rec, cams_for, projected_circle, Reader, MAP  # noqa: E402
from ball_rig import load_calib, W, CAMS, BALL_R  # noqa: E402
from timebase import TakeClock  # noqa: E402

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
TIPS = (4, 8, 12, 16, 20)


def proj(cam, X):
    uv, _ = cv2.projectPoints(np.asarray(X, float).reshape(-1, 3), cv2.Rodrigues(cam.R)[0], cam.t, cam.K, cam.dist)
    return uv.reshape(-1, 2)


def panel(img, cam, X, R, tmap, kp):
    cx, cy, r = projected_circle(cam, X)
    out = img.copy()
    pix, _ = pixel_labels(img, cx, cy, r, step=2)
    n, ok = backproject_to_sphere(cam, pix, X, BALL_R)
    if len(n):
        lp, _ = tmap.lookup(n @ R)
        blue = np.exp(lp) > 0.5
        for (u, v), b in zip(pix[ok].astype(int), blue):
            out[v - 1:v + 1, u - 1:u + 1] = (255, 70, 0) if b else (0, 225, 235)
    cv2.circle(out, (int(cx), int(cy)), int(r), (255, 255, 255), 3, cv2.LINE_AA)
    if kp is not None and np.isfinite(kp).all():
        P = proj(cam, kp)
        for a, b in BONES:
            cv2.line(out, tuple(P[a].astype(int)), tuple(P[b].astype(int)), (60, 230, 60), 4, cv2.LINE_AA)
        for j in TIPS:
            cv2.circle(out, tuple(P[j].astype(int)), 9, (255, 0, 255), -1, cv2.LINE_AA)
    half = int(1.9 * r)
    x0, y0 = int(np.clip(cx - half, 0, img.shape[1] - 2 * half)), int(np.clip(cy - half, 0, img.shape[0] - 2 * half))
    c = lambda im: cv2.resize(im[y0:y0 + 2 * half, x0:x0 + 2 * half], (360, 360))
    return np.hstack([c(img), c(out)])


def inset(path, tips, size=360):
    """Top view (x right, z down=away) and side view (z right, y down) of the ball path, cam1 frame, metres."""
    im = np.full((size, size, 3), 25, np.uint8)
    if len(path) == 0:
        return im
    ctr = np.nanmedian(path, 0)
    s = size / 0.25
    def to(p, a, b, off):
        return (int(size / 2 + (p[a] - ctr[a]) * s), int(off + (p[b] - ctr[b]) * s))
    for a, b, off, lab in ((0, 2, size * 0.27, "top view"), (2, 1, size * 0.75, "side view")):
        cv2.putText(im, lab, (8, int(off - size * 0.2)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        pts = [to(p, a, b, off) for p in path if np.isfinite(p).all()]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cv2.line(im, p0, p1, (0, 200, 255), 2, cv2.LINE_AA)
        if pts:
            cv2.circle(im, pts[-1], int(BALL_R * s), (0, 225, 235), 2, cv2.LINE_AA)
        if tips is not None and np.isfinite(tips).all():
            for tp in tips:
                cv2.circle(im, to(tp, a, b, off), 5, (255, 0, 255), -1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take")
    ap.add_argument("out")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    tid = a.take
    calib = load_calib()
    cams, b3 = cams_for(tid, calib)
    tmap = TapeMap.load(MAP)
    ori = np.load(W / "ball_orient" / f"{tid}.npz")
    hd = np.load(W / "hand3d" / f"{tid}.npz", allow_pickle=True)
    clock = TakeClock(W, tid)
    rec = take_rec(tid)
    readers = {c: Reader(rec["cams"][c]["file"]) for c in CAMS}
    shift = {"cam1": 0.0, "cam2": float(b3["sync_shift_cam2"]), "cam3": float(b3["sync_shift_cam3"])}
    fps = 1.0 / np.median(np.diff(ori["t"]))
    tmp = pathlib.Path(tempfile.gettempdir()) / f"demo_{tid}.mp4"
    vw = None
    path = []
    for k in range(a.start, min(a.start + a.n, len(ori["t"]))):
        f1 = ori["frame_cam1"][k]
        q = ori["quat_c1_wxyz"][k]
        kk = int(np.argmin(np.abs(b3["frame_cam1"] - f1)))
        X = b3["X_cam1"][kk]
        if not (np.all(np.isfinite(q)) and np.isfinite(X).all()):
            continue
        R = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        kp = hd["kp3d"][k] if hd["valid"][k] else None
        path.append(X)
        rows = []
        for c in CAMS:
            fi = f1 if c == "cam1" else clock.frame_at(c, clock.time_of("cam1", f1) + shift[c])
            img = readers[c].get(fi)
            if img is None:
                rows.append(np.zeros((360, 720, 3), np.uint8))
                continue
            rows.append(panel(img, cams[c], X, R, tmap, kp))
        left = np.vstack(rows)
        tips = hd["kp3d"][k][list(TIPS[:4])] if hd["valid"][k] else None
        side = np.vstack([inset(path[-60:], tips, 360), np.full((720, 360, 3), 25, np.uint8)])
        txt = [f"{tid}  t = {ori['t'][k] - ori['t'][a.start]:5.2f} s", "rows: main / right-front / left-front",
               "left: camera   right: reconstruction", "blue/yellow: tape map at tracked pose",
               "green: 3-D hand   magenta: fingertips", f"tracking ll {ori['ll'][k]:.2f}"]
        for i, s_ in enumerate(txt):
            cv2.putText(side, s_, (10, 400 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        frame = np.hstack([left, side])
        if vw is None:
            vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
        vw.write(frame)
    vw.release()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(tmp.read_bytes())
    tmp.unlink()
    print(out, len(path), "frames at", round(fps, 1), "fps")


if __name__ == "__main__":
    main()

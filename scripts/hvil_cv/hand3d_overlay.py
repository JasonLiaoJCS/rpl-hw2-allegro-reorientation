"""Reproject the fitted 3-D hand into all three views for visual checks.

Draws, per view (crop around the ball): MediaPipe 2-D landmarks (grey), the fitted model's
skeleton (green, fingertips magenta), model nail dots (magenta squares), detected red blobs
(red crosses), assigned blob -> model nail (yellow line) and the reprojected ball (blue).

Usage: python hand3d_overlay.py TAKE [K ...] [--fit]   K = grid indices (default 5 spread)
  --fit  refit those frames from scratch instead of reading work/hand3d/<take>.npz
Writes work/hand3d_debug/<take>_<K>.jpg
"""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import hand3d as H  # noqa: E402
from hands2d import BONES as MP_BONES  # noqa: E402

OUTD = H.W / "hand3d_debug"


def grab(path, idx):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


def project_px(td, c, X):
    R, t = td.P[c]
    cal = td.calib[c]
    rv, _ = cv2.Rodrigues(R)
    uv, _ = cv2.projectPoints(np.asarray(X, float).reshape(-1, 1, 3), rv, t.astype(float), cal["K"], cal["dist"])
    return uv.reshape(-1, 2)


def draw_view(img, td, c, fi, kp3, nails3, ball3, assign_c, V_c):
    h = td.H[c]
    j = int(round(fi))
    if h["plausible"][j]:
        for a, b in MP_BONES:
            cv2.line(img, tuple(h["kp"][j][a].astype(int)), tuple(h["kp"][j][b].astype(int)), (150, 150, 150), 1)
    if ball3 is not None and np.all(np.isfinite(ball3)):
        cen = project_px(td, c, ball3[None])[0]
        R, t = td.P[c]
        depth = (R @ ball3 + t)[2]
        rpx = td.f[c] * H.BALL_R / depth
        cv2.circle(img, tuple(cen.astype(int)), int(rpx), (255, 0, 0), 2)
    for d in h["dots"][j]:
        if np.isfinite(d[0]):
            cv2.drawMarker(img, (int(d[0]), int(d[1])), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
    if kp3 is not None and np.all(np.isfinite(kp3)):
        P = project_px(td, c, kp3)
        for a, b in MP_BONES:
            cv2.line(img, tuple(P[a].astype(int)), tuple(P[b].astype(int)), (0, 220, 0), 2)
        for k in (4, 8, 12, 16, 20):
            cv2.circle(img, tuple(P[k].astype(int)), 6, (255, 0, 255), 2)
        N = project_px(td, c, nails3)
        for n, p in enumerate(N):
            cv2.rectangle(img, tuple((p - 5).astype(int)), tuple((p + 5).astype(int)), (255, 0, 255), 1)
            if assign_c and n in assign_c:
                # blob used for the 3-D nail, redistorted to pixels
                q = project_px_norm(td, c, assign_c[n])
                cv2.line(img, tuple(p.astype(int)), tuple(q.astype(int)), (0, 255, 255), 2)
    return img


def project_px_norm(td, c, uvn):
    cal = td.calib[c]
    pts = np.array([[uvn[0], uvn[1], 1.0]])
    uv, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cal["K"], cal["dist"])
    return uv.reshape(2)


def crop(img, centre, half=330):
    Hh, Ww = img.shape[:2]
    x0 = int(np.clip(centre[0] - half * 1.4, 0, Ww - 1))
    y0 = int(np.clip(centre[1] - half, 0, Hh - 1))
    return img[y0:int(min(Hh, centre[1] + half)), x0:int(min(Ww, centre[0] + half * 1.4))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take")
    ap.add_argument("ks", nargs="*", type=int)
    ap.add_argument("--fit", action="store_true")
    a = ap.parse_args()
    td = H.TakeData(a.take)
    tpl = H.Template(json.loads(H.TPL.read_text(encoding="utf-8")))
    ft = H.Fitter(tpl, td)
    z = None if a.fit else np.load(H.W / "hand3d" / f"{a.take}.npz")
    ks = a.ks or list(np.linspace(10, len(td.f1) - 10, 5).astype(int))
    OUTD.mkdir(exist_ok=True)
    rec = td.rec
    t1s = td.clock.time_of("cam1", td.f1)
    for k in ks:
        V = td.views(k)
        ball = td.ball[k] if np.all(np.isfinite(td.ball[k])) else None
        if a.fit:
            fit = ft.fit_frame(V, ball, None)
            kp3, nails3, asg = (fit["kp"], fit["nails"], fit["nobs"]) if fit else (None, None, {})
            info = f"lm {fit['lm_px']:.1f}px dots {fit['n_dots']} {fit['dot_px']:.1f}px pen {fit['pen_mm']:.1f}mm" if fit else "no fit"
        else:
            kp3, nails3, asg = z["kp3d"][k], z["nails"][k], {}
            info = f"lm {z['lm_px'][k]:.1f}px dots {z['n_dots'][k]} {z['dot_px'][k]:.1f}px valid {bool(z['valid'][k])}"
        tiles = []
        for c in H.CAMS:
            fi = td.f1[k] if c == "cam1" else td.clock.frame_at(c, t1s[k] + td.shift[c])
            if not np.isfinite(fi):
                continue
            img = grab(rec["cams"][c]["file"], round(fi))
            if img is None:
                continue
            img = draw_view(img, td, c, fi, kp3, nails3, ball, asg.get(c), V.get(c))
            cen = project_px(td, c, ball[None])[0] if ball is not None else np.array([960, 540])
            tile = cv2.resize(crop(img, cen), (640, 470))
            cv2.putText(tile, c, (8, 24), 0, 0.8, (255, 255, 255), 2)
            tiles.append(tile)
        im = np.hstack(tiles)
        cv2.putText(im, f"{a.take} k={k} {info}", (8, im.shape[0] - 10), 0, 0.7, (0, 255, 255), 2)
        p = OUTD / f"{a.take}_{k:04d}.jpg"
        cv2.imencode(".jpg", im)[1].tofile(str(p))
        print(p, info)


if __name__ == "__main__":
    main()

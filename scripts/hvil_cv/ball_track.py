"""Per-frame 2-D ball circle (centre, radius) from colour.

Yellow-green felt plus blue tape form the ball; the hand and the black cloth do not.
The silhouette is filled, its outer contour is fitted with a RANSAC circle so that
edges cut by fingers are rejected. Output: NPZ with t (s), cx, cy, r (px), score.

Usage: python ball_track.py VIDEO --out ball.npz [--debug-every N --debug-dir DIR]
"""
import argparse, pathlib
import cv2
import numpy as np

YELLOW = ((28, 70, 90), (48, 255, 255))      # OpenCV HSV, H in [0,180); ball felt ~34, wooden chair ~24
BLUE = ((95, 90, 50), (130, 255, 255))


def ball_mask(bgr, prev=None, r_range=(25, 140)):
    """Filled silhouette of the ball (half-resolution image coordinates).

    Candidates are yellow+blue components. The ball is the one that (a) carries blue tape
    (other yellow things in the room, e.g. the chair, do not), (b) is roughly round, (c) has a
    plausible radius, and (d) when a previous detection exists, lies close to it.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    y = cv2.inRange(hsv, *YELLOW)
    b = cv2.inRange(hsv, *BLUE)
    m = cv2.morphologyEx(y | b, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m)
    best, best_s, best_fill = 0, -1.0, None
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 400:
            continue
        comp = (lab == i).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(comp)
        cv2.drawContours(filled, cnts, -1, 255, -1)
        fa = int(np.count_nonzero(filled))
        (cx, cy), rr = cv2.minEnclosingCircle(max(cnts, key=cv2.contourArea))
        if not (r_range[0] <= rr <= r_range[1]):
            continue
        blue_frac = np.count_nonzero(b & filled) / max(fa, 1)
        yellow_frac = np.count_nonzero(y & filled) / max(fa, 1)
        if blue_frac < 0.02 or yellow_frac < 0.25:
            continue
        roundness = fa / (np.pi * rr * rr)          # 1 for a full disc, lower when occluded/elongated
        s = roundness * min(blue_frac, 0.3) * np.sqrt(fa)
        if prev is not None and np.all(np.isfinite(prev)):
            d = np.hypot(cx - prev[0], cy - prev[1])
            s *= np.exp(-(d / (1.5 * max(prev[2], 10))) ** 2)
        if s > best_s:
            best, best_s, best_fill = i, s, filled
    if best == 0:
        return None, y
    return best_fill, y


def fit_circle(pts):
    A = np.c_[2 * pts, np.ones(len(pts))]
    b = (pts ** 2).sum(1)
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    r = np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 1e-9))
    return c[0], c[1], r


def ransac_circle(pts, iters=200, tol=2.5, rng=np.random.default_rng(0)):
    best = None
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        try:
            cx, cy, r = fit_circle(s)
        except np.linalg.LinAlgError:
            continue
        d = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        inl = d < tol
        if best is None or inl.sum() > best[1].sum():
            best = ((cx, cy, r), inl)
    (cx, cy, r), inl = best
    cx, cy, r = fit_circle(pts[inl])
    return cx, cy, r, inl.mean()


def track(video, scale=0.5, debug_every=0, debug_dir=None):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = {k: [] for k in ("t", "cx", "cy", "r", "score")}
    i = 0
    prev, miss = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        m, _ = ball_mask(small, prev if miss < 15 else None)
        cx = cy = r = sc = np.nan
        if m is not None:
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            pts = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
            if len(pts) >= 30:
                cx, cy, r, sc = ransac_circle(pts[:: max(1, len(pts) // 300)])
                prev = (cx, cy, r)                      # half-resolution coordinates
                cx, cy, r = cx / scale, cy / scale, r / scale
        miss = 0 if np.isfinite(cx) else miss + 1
        for k, v in zip(out, (t, cx, cy, r, sc)):
            out[k].append(v)
        if debug_every and i % debug_every == 0 and np.isfinite(cx):
            vis = frame.copy()
            cv2.circle(vis, (int(cx), int(cy)), int(r), (0, 0, 255), 3)
            cv2.circle(vis, (int(cx), int(cy)), 4, (0, 0, 255), -1)
            p = pathlib.Path(debug_dir) / f"{pathlib.Path(video).stem}_{i:05d}.jpg"
            cv2.imencode(".jpg", cv2.resize(vis, None, fx=0.5, fy=0.5))[1].tofile(str(p))
        i += 1
    cap.release()
    return {k: np.asarray(v, float) for k, v in out.items()}, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--debug-every", type=int, default=0)
    ap.add_argument("--debug-dir")
    a = ap.parse_args()
    if a.debug_dir:
        pathlib.Path(a.debug_dir).mkdir(parents=True, exist_ok=True)
    res, fps = track(a.video, debug_every=a.debug_every, debug_dir=a.debug_dir)
    ok = np.isfinite(res["cx"])
    np.savez(a.out, fps=fps, **res)
    print(f"{pathlib.Path(a.video).name}: {len(ok)} frames, detected {ok.mean():.1%}, "
          f"radius median {np.nanmedian(res['r']):.1f}px, inlier score median {np.nanmedian(res['score']):.2f}")


if __name__ == "__main__":
    main()

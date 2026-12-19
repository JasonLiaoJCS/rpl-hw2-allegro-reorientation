"""Intrinsic calibration of one phone from its checkerboard clip (C0a).

Runs in the separate CV environment and is never imported by training.
Board: 10 x 7 squares printed at 24.08 mm (measured), so 9 x 6 inner corners.

Usage:
  python calib_intrinsics.py VIDEO [VIDEO ...] --out cam1_intrinsics.json [--step 6]
"""
import argparse, json, pathlib, sys
import cv2
import numpy as np

PATTERN = (9, 6)
SQUARE_M = 0.02408


def board_points():
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_M
    return objp


def detect(videos, step):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    found, size = [], None
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        if not cap.isOpened():
            sys.exit(f"cannot open {v}")
        i = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % step == 0:
                ok, img = cap.retrieve()
                if not ok:
                    break
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                size = gray.shape[::-1]
                small = cv2.resize(gray, None, fx=0.5, fy=0.5)
                ok, c = cv2.findChessboardCorners(small, PATTERN, flags | cv2.CALIB_CB_FAST_CHECK)
                if ok:
                    c = cv2.cornerSubPix(gray, c * 2.0, (11, 11), (-1, -1), crit)
                    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
                    found.append({"video": pathlib.Path(v).name, "frame": i, "corners": c, "sharp": sharp})
            i += 1
        cap.release()
    return found, size


def spread_select(found, k):
    """Prefer sharp views and spread across board positions/orientations."""
    if len(found) <= k:
        return found
    feats = []
    for f in found:
        c = f["corners"].reshape(-1, 2)
        ctr = c.mean(0)
        span = c.max(0) - c.min(0)
        v = c[PATTERN[0] - 1] - c[0]
        feats.append([ctr[0] / 1920, ctr[1] / 1080, span[0] / 1920, span[1] / 1080, np.arctan2(v[1], v[0]) / np.pi])
    feats = np.array(feats)
    sharp = np.array([f["sharp"] for f in found])
    keep = sharp >= np.percentile(sharp, 30)
    idx = np.where(keep)[0]
    chosen = [idx[np.argmax(sharp[idx])]]
    while len(chosen) < k:
        d = np.min(np.linalg.norm(feats[idx][:, None] - feats[chosen][None], axis=2), axis=1)
        chosen.append(idx[int(np.argmax(d))])
    return [found[i] for i in chosen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--max-views", type=int, default=60)
    a = ap.parse_args()
    found, size = detect(a.videos, a.step)
    print(f"checkerboard found in {len(found)} sampled frames", flush=True)
    if len(found) < 10:
        sys.exit("too few checkerboard views")
    sel = spread_select(found, a.max_views)
    objp = board_points()
    obj = [objp] * len(sel)
    img = [f["corners"] for f in sel]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None, flags=cv2.CALIB_RATIONAL_MODEL * 0)
    per = []
    for o, ip, r, t in zip(obj, img, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        per.append(float(np.sqrt(np.mean(np.sum((proj - ip) ** 2, axis=2)))))
    # drop worst 10% and refit once
    thr = np.percentile(per, 90)
    keep = [i for i, e in enumerate(per) if e <= thr]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera([obj[i] for i in keep], [img[i] for i in keep], size, None, None)
    res = {
        "image_size": list(size), "rms_px": rms, "K": K.tolist(), "dist": dist.ravel().tolist(),
        "views_used": len(keep), "views_found": len(found), "square_m": SQUARE_M, "pattern_inner": list(PATTERN),
        "frames": [{"video": sel[i]["video"], "frame": sel[i]["frame"]} for i in keep],
        "fov_deg": [float(2 * np.degrees(np.arctan(size[0] / (2 * K[0, 0])))), float(2 * np.degrees(np.arctan(size[1] / (2 * K[1, 1]))))],
    }
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("rms_px", "views_used", "views_found", "fov_deg")}), flush=True)
    print("fx fy cx cy:", K[0, 0], K[1, 1], K[0, 2], K[1, 2], flush=True)


if __name__ == "__main__":
    main()

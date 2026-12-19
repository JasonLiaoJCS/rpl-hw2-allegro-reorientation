"""Detect the 9x6 inner-corner checkerboard in every STEP-th frame of a clip and cache it.

Corner order is canonicalised so that the same physical corner gets the same index in
every camera: (a) rows of 9 run so that the image-plane cross product of the row and
column directions is positive (front side of the printed board), and (b) the first
square (between corners 0,1,9,10) is the dark one; the 10x7-square board is not
180-degree symmetric in colour, so this fixes the remaining ambiguity.

Output NPZ: frame (n,), corners (n,54,2) float32 full-res px, sharp (n,), dark_contrast (n,),
fps, size, nb_frames.
Usage: python detect_board.py VIDEO --out board.npz [--step 1] [--threads 2]
"""
import argparse, pathlib
import cv2
import numpy as np

PATTERN = (9, 6)
SQUARE_M = 0.02408


def board_points():
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_M
    return objp


def square_mean(gray, quad):
    m = np.zeros(gray.shape, np.uint8)
    c = quad.mean(0)
    q = (c + 0.6 * (quad - c)).astype(np.int32)  # shrink to avoid edges
    cv2.fillConvexPoly(m, q, 255)
    return cv2.mean(gray, m)[0]


def canonical(corners, gray):
    g = corners.reshape(PATTERN[1], PATTERN[0], 2)
    cands = [g, g[::-1, ::-1], g[:, ::-1], g[::-1, :]]
    best = None
    for h in cands:
        dx, dy = h[0, 1] - h[0, 0], h[1, 0] - h[0, 0]
        if dx[0] * dy[1] - dx[1] * dy[0] <= 0:
            continue
        q0 = np.array([h[0, 0], h[0, 1], h[1, 1], h[1, 0]])
        q1 = np.array([h[0, 1], h[0, 2], h[1, 2], h[1, 1]])
        contrast = square_mean(gray, q1) - square_mean(gray, q0)  # >0 when first square dark
        if best is None or contrast > best[1]:
            best = (h, contrast)
    h, contrast = best
    return h.reshape(-1, 1, 2), contrast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    cv2.setNumThreads(a.threads)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    nb = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fr, cs, sh, ct = [], [], [], []
    i, size = 0, None
    while True:
        if not cap.grab():
            break
        if i % a.step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            size = gray.shape[::-1]
            small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            ok, c = cv2.findChessboardCorners(small, PATTERN, flags)
            if ok:
                c = cv2.cornerSubPix(gray, c * 2.0, (11, 11), (-1, -1), crit)
                c, contrast = canonical(c, gray)
                x0, y0 = np.maximum(c.reshape(-1, 2).min(0).astype(int) - 10, 0)
                x1, y1 = c.reshape(-1, 2).max(0).astype(int) + 10
                sharp = cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F).var()
                fr.append(i); cs.append(c.reshape(-1, 2)); sh.append(sharp); ct.append(contrast)
        i += 1
    cap.release()
    np.savez_compressed(a.out, frame=np.array(fr, int), corners=np.array(cs, np.float32).reshape(-1, 54, 2),
                        sharp=np.array(sh), dark_contrast=np.array(ct), fps=fps, size=np.array(size), nb_frames=i)
    print(f"{pathlib.Path(a.video).name}: {i} frames read, board in {len(fr)} "
          f"(min first-square contrast {min(ct) if ct else float('nan'):.1f})", flush=True)


if __name__ == "__main__":
    main()

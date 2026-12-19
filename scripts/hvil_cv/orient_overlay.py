"""Overlay the tape map, rotated by the tracked orientation, on the real images (visual check).

Left half of each panel: the camera image. Right half: the same image with every sampled ball
pixel recoloured by the map's prediction (blue = tape, yellow = felt). A correct orientation makes
the predicted tape fall on the real tape in all three views.

Usage: python orient_overlay.py TAKE INDEX [INDEX ...]   (indices into ball_orient/<take>.npz)
"""
import pathlib, sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ball_pose import TapeMap, pixel_labels, backproject_to_sphere  # noqa: E402
from ball_orient import take_rec, cams_for, projected_circle, Reader, MAP  # noqa: E402
from ball_rig import load_calib, W, CAMS, BALL_R  # noqa: E402
from timebase import TakeClock  # noqa: E402


def main(tid, idxs):
    calib = load_calib()
    cams, b3 = cams_for(tid, calib)
    tmap = TapeMap.load(MAP)
    ori = np.load(W / "ball_orient" / f"{tid}.npz")
    clock = TakeClock(W, tid)
    rec = take_rec(tid)
    shift = {"cam2": float(b3["sync_shift_cam2"]), "cam3": float(b3["sync_shift_cam3"])}
    for k in idxs:
        f1 = ori["frame_cam1"][k]
        q = ori["quat_c1_wxyz"][k]
        R = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        kk = int(np.argmin(np.abs(b3["frame_cam1"] - f1)))
        X = b3["X_cam1"][kk]
        panels = []
        for c in CAMS:
            fi = f1 if c == "cam1" else clock.frame_at(c, clock.time_of("cam1", f1) + shift.get(c, 0.0))
            img = Reader(rec["cams"][c]["file"]).get(fi)
            cx, cy, r = projected_circle(cams[c], X)
            pix, lab = pixel_labels(img, cx, cy, r, step=2)
            n, ok = backproject_to_sphere(cams[c], pix, X, BALL_R)
            lp, _ = tmap.lookup(n @ R)
            pred = np.exp(lp) > 0.5
            pim = img.copy()
            for (u, v), pb in zip(pix[ok].astype(int), pred):
                pim[v - 1:v + 1, u - 1:u + 1] = (255, 60, 0) if pb else (0, 230, 230)
            x0, y0 = int(max(cx - 1.4 * r, 0)), int(max(cy - 1.4 * r, 0))
            x1, y1 = int(cx + 1.4 * r), int(cy + 1.4 * r)
            crop = lambda im: cv2.resize(im[y0:y1, x0:x1], (300, 300))
            panels.append(np.hstack([crop(img), crop(pim)]))
        out = W / "orient_overlay" / f"{tid}_{k:04d}.jpg"
        out.parent.mkdir(exist_ok=True)
        cv2.imencode(".jpg", np.vstack(panels))[1].tofile(str(out))
        print(out, "ll", float(ori["ll"][k]))


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]])

"""Visual sync check from the moving checkerboard: for each camera pair (cam1, camX) and each
time window, triangulate the corners from the two views with camX shifted by s frames and
find the s minimising reprojection error. A correct audio sync gives s ~ 0 everywhere; a
drift shows as s changing with time.
Usage: python sync_window_check.py WORK TAG TAKE [--win 10]"""
import argparse, json, pathlib, sys
import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from calib_rig import load, interp, motion_at, triangulate, T_to_rt, project
from timebase import TakeClock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work"); ap.add_argument("tag"); ap.add_argument("take")
    ap.add_argument("--win", type=float, default=10.0)
    ap.add_argument("--rig")
    ap.add_argument("--nominal", action="store_true", help="use frame index x nominal fps instead of PTS")
    a = ap.parse_args()
    W = pathlib.Path(a.work)
    rig = json.loads((pathlib.Path(a.rig) if a.rig else W / f"rig_{a.tag}.json").read_text(encoding="utf-8"))
    sync = {t["take_id"]: t for t in json.loads((W / "sync.json").read_text(encoding="utf-8"))["takes"]}[a.take]
    intr = {c: {"K": np.array(v["K"]), "dist": np.array(v["dist"])} for c, v in rig["intrinsics"].items()}
    Tc = {}
    for c, e in rig["extrinsics"].items():
        T = np.eye(4); T[:3, :3] = np.array(e["R"]); T[:3, 3] = e["t"]; Tc[c] = T
    D = {c: load(W / "board", c, a.tag) for c in ("cam1", "cam2", "cam3")}
    fps = 60000 / 1001
    shifts = np.arange(-4, 4.01, 0.25)
    res = {}
    clock = TakeClock(W, a.take)
    for c in ("cam2", "cam3"):
        if a.nominal:  # old mapping: frame index * nominal fps (shows the drift)
            dd = sync["cams"][c]["delta_frames"]
            mapf = lambda f, dd=dd: f + dd
        else:
            mapf = lambda f, c=c: float(clock.map_frame(c, f))
        frames = [int(f) for f in D["cam1"]["frame"] if 2.0 < motion_at(D["cam1"], int(f)) < 40]
        wins = {}
        for f in frames:
            wins.setdefault(int(f / fps // a.win), []).append(f)
        res[c] = []
        for w, fl in sorted(wins.items()):
            errs = []
            for s in shifts:
                e_all = []
                for f in fl[::2]:
                    u, _ = interp(D[c], mapf(f) + s)
                    if u is None:
                        continue
                    uv = {"cam1": D["cam1"]["corners"][D["cam1"]["idx"][f]].astype(float), c: u.astype(float)}
                    nrm = [cv2.undistortPoints(uv[k].reshape(-1, 1, 2), intr[k]["K"], intr[k]["dist"]).reshape(-1, 2) for k in ("cam1", c)]
                    X = triangulate(nrm, [Tc[k][:3] for k in ("cam1", c)])
                    for k in ("cam1", c):
                        r, t = T_to_rt(Tc[k])
                        e_all.append(np.sum((project(X, intr[k]["K"], intr[k]["dist"], r, t) - uv[k]) ** 2, 1))
                errs.append(np.sqrt(np.mean(np.concatenate(e_all))) if e_all else np.nan)
            errs = np.array(errs)
            if np.all(np.isnan(errs)):
                continue
            k = int(np.nanargmin(errs))
            n = sum(interp(D[c], mapf(f))[0] is not None for f in fl[::2])
            res[c].append({"t0_s": w * a.win, "n": n, "best_shift_frames": float(shifts[k]), "rms_best": float(errs[k]),
                           "rms_at_0": float(errs[list(shifts).index(0.0)])})
            print(f"{c} window {w * a.win:5.0f}-{(w + 1) * a.win:4.0f}s n={n:4d} best shift {shifts[k]:+.2f} f (rms {errs[k]:.2f}px, at 0: {errs[list(shifts).index(0.0)]:.2f}px)", flush=True)
    for c in res:
        b = np.array([[r["best_shift_frames"], r["n"]] for r in res[c] if r["n"] >= 5])
        if len(b):
            print(f"{c}: n-weighted mean best shift {np.average(b[:, 0], weights=b[:, 1]):+.2f} frames, range {b[:, 0].min():+.2f}..{b[:, 0].max():+.2f}")
    (W / f"sync_window_check_{a.take}{'_nominal' if a.nominal else ''}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

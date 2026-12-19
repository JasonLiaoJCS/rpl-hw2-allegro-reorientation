"""Frame <-> time mapping using each clip's real presentation timestamps (PTS).

The phones' frame intervals differ from nominal 1001/60000 s by up to ~540 ppm (cam1 and
cam3 run ~30-50 ms "short" over 95 s), so `camX_frame = cam1_frame + delta_s * 59.94` drifts
by 1-2 frames over a long take. Use PTS instead:
    t1 = PTS_cam1[f1];  tX = t1 + delta_s(camX);  fX = fractional index where PTS_camX == tX.

Build the PTS cache once:  python timebase.py WORK_DIR   (writes WORK/pts/<cam>_<stem>.npy)
"""
import json, pathlib, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))


def pts_path(work, cam, clip_name):
    return pathlib.Path(work) / "pts" / f"{cam}_{pathlib.Path(clip_name).stem}.npy"


class TakeClock:
    """Synchronised time base for one take."""

    def __init__(self, work, take_id):
        W = pathlib.Path(work)
        take = {t["take_id"]: t for t in json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]}[take_id]
        sync = {t["take_id"]: t for t in json.loads((W / "sync.json").read_text(encoding="utf-8"))["takes"]}[take_id]
        self.delta_s = {c: v["delta_s"] for c, v in sync["cams"].items()}
        self.pts = {c: np.load(pts_path(W, c, take["cams"][c]["name"])) for c in take["cams"]}

    def time_of(self, cam, frame):
        """frame (may be fractional) of `cam` -> time on cam1's clock (s)."""
        p = self.pts[cam]
        t = np.interp(frame, np.arange(len(p)), p)
        return t - self.delta_s[cam]

    def frame_at(self, cam, t1):
        """time on cam1's clock -> fractional frame index of `cam` (nan outside the clip)."""
        p = self.pts[cam]
        tx = np.asarray(t1, float) + self.delta_s[cam]
        f = np.interp(tx, p, np.arange(len(p)), left=np.nan, right=np.nan)
        return f

    def map_frame(self, cam, f1):
        """cam1 frame -> fractional frame of `cam`."""
        return self.frame_at(cam, self.time_of("cam1", f1))


def build(work):
    from frame_times import pts
    W = pathlib.Path(work)
    (W / "pts").mkdir(exist_ok=True)
    takes = json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]
    jobs = [(c, v["name"], v["file"]) for t in takes for c, v in t["cams"].items()]

    def one(j):
        c, name, f = j
        out = pts_path(W, c, name)
        if not out.exists():
            np.save(out, pts(f))
        p = np.load(out)
        dev = p - np.arange(len(p)) * 1001 / 60000
        return c, name, len(p), float(dev[-1] * 1000)

    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(one, jobs))
    per = {}
    for c, name, n, d in rows:
        per.setdefault(c, []).append(d)
    for c, v in sorted(per.items()):
        v = np.array(v)
        print(f"{c}: PTS minus nominal at clip end: min {v.min():+.1f} ms, median {np.median(v):+.1f} ms, max {v.max():+.1f} ms over {len(v)} clips")


if __name__ == "__main__":
    build(sys.argv[1])

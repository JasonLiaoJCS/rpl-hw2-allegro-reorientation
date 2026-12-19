"""Per-frame presentation timestamps of a clip (ffprobe), and how far they deviate from
index / nominal fps (variable frame rate check).
Usage: python frame_times.py VIDEO [VIDEO ...] [--save-dir DIR]"""
import argparse, json, pathlib, subprocess
import numpy as np

FFPROBE = "ffprobe"


def pts(video):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                          "-of", "csv=p=0", str(video)], capture_output=True, text=True)
    t = []
    for line in out.stdout.split():
        v = [x for x in line.split(",") if x and x != "N/A"]
        if v:
            t.append(float(v[0]))
    return np.sort(np.array(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--save-dir")
    a = ap.parse_args()
    for v in a.videos:
        t = pts(v)
        dt = np.diff(t)
        nom = np.median(dt)
        dev = t - (t[0] + np.arange(len(t)) * 1001 / 60000)
        gaps = np.where(dt > 1.5 * nom)[0]
        print(f"{pathlib.Path(v).name}: n={len(t)} t0={t[0]:.4f} median dt {nom*1000:.3f} ms, "
              f"index-vs-pts deviation max {np.abs(dev).max()*1000:.1f} ms (end {dev[-1]*1000:+.1f} ms), gaps>1.5dt: {len(gaps)} "
              + (f"first at frames {gaps[:5].tolist()} sizes {np.round(dt[gaps[:5]]*1000,1).tolist()} ms" if len(gaps) else ""))
        if a.save_dir:
            np.save(pathlib.Path(a.save_dir) / (pathlib.Path(v).stem + "_pts.npy"), t)


if __name__ == "__main__":
    main()

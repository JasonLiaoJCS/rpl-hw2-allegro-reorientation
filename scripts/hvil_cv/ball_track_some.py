"""Run ball_track_all.job on a chosen list of clips (same output format and location, so
ball_track_all.py will skip them later). Usage: python ball_track_some.py VIDEO [VIDEO ...] [--workers 3]"""
import argparse, pathlib, sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import ball_track_all  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(ball_track_all.job, [pathlib.Path(v) for v in a.videos]):
            print(r, flush=True)

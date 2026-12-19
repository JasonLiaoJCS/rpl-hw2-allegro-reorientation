"""Run ball_track.track on every clip of every camera (parallel, resumable)."""
import pathlib, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import ball_track  # noqa: E402

RAW = pathlib.Path(__file__).resolve().parents[3] / "human_video_il" / "raw"
OUT = RAW.parent / "work" / "ball2d"


def job(v):
    cam = v.parts[-3]
    out = OUT / cam / (v.stem + ".npz")
    if out.exists():
        return f"skip {cam}/{v.name}"
    out.parent.mkdir(parents=True, exist_ok=True)
    res, fps = ball_track.track(v)
    np.savez(out, fps=fps, clip=str(v.relative_to(RAW)), **res)
    ok = np.isfinite(res["cx"])
    return f"{cam}/{v.parent.name[:12]}/{v.name}: {ok.mean():.1%} detected, r~{np.nanmedian(res['r']):.0f}px"


if __name__ == "__main__":
    vids = sorted(RAW.glob("cam*/*/*.MOV"))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        for f in as_completed([ex.submit(job, v) for v in vids]):
            print(f.result(), flush=True)
    print(f"done {len(vids)} clips in {time.time() - t0:.0f}s", flush=True)

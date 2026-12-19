"""Track ball orientation (fixed tape map) for every motion take, in parallel. Resumable."""
import json, pathlib, sys
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ball_rig import W  # noqa: E402

MOTION = ("A1", "A2", "A3", "A4", "A5", "B1", "B2", "D1", "D2", "D3", "D4", "E1", "E2", "E3", "E4", "F1", "C4")


def job(tid):
    import io, contextlib
    import ball_orient
    if (W / "ball_orient" / f"{tid}.npz").exists():
        return f"skip {tid}"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ball_orient.run("track", tid)
    return buf.getvalue().strip()


if __name__ == "__main__":
    takes = json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]
    rep = {r["take"]: r for r in json.loads((W / "ball3d" / "report.json").read_text(encoding="utf-8"))}
    tids = [t["take_id"] for t in takes if t["code"] in MOTION and t["take_id"] in rep and rep[t["take_id"]]["trusted"]]
    print(f"{len(tids)} takes", flush=True)
    with ProcessPoolExecutor(max_workers=5) as ex:
        for f in as_completed([ex.submit(job, t) for t in tids]):
            print(f.result(), flush=True)
    print("done", flush=True)

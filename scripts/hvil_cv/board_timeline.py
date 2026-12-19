"""Print when each camera sees the board, on cam1's clock (seconds), as merged intervals,
plus per-interval median corner motion and board size. Usage: python board_timeline.py BOARD_DIR TAG TAKE SYNC"""
import json, pathlib, sys
import numpy as np

b, tag, take, syncp = sys.argv[1:5]
sync = {t["take_id"]: t for t in json.loads(pathlib.Path(syncp).read_text(encoding="utf-8"))["takes"]}[take]
for c in ("cam1", "cam2", "cam3"):
    z = np.load(pathlib.Path(b) / f"{c}_{tag}.npz")
    fr, co = z["frame"], z["corners"]
    fps = float(z["fps"])
    t1 = (fr - sync["cams"][c]["delta_frames"]) / fps  # cam1 clock
    segs, s0 = [], 0
    for i in range(1, len(fr) + 1):
        if i == len(fr) or fr[i] - fr[i - 1] > 6:
            segs.append((s0, i - 1)); s0 = i
    span = np.ptp(co, axis=1).max(1)
    print(f"{c}: {len(fr)} detections, {len(segs)} intervals")
    for s, e in segs:
        if e - s < 5:
            continue
        mv = np.abs(np.diff(co[s:e + 1], axis=0)).max((1, 2))
        print(f"   {t1[s]:7.2f}-{t1[e]:7.2f}s n={e - s + 1:4d} motion med {np.median(mv):5.1f}px  board span {np.median(span[s:e + 1]):5.0f}px")

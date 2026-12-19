"""Contact sheet: the three cameras at the same synchronized instants (cam1 clock).
Usage: python sync_sheet.py WORK TAKE_ID OUT.jpg t1 [t2 ...]   (t in seconds on cam1's clock)
Each row = one instant; columns cam1 cam2 cam3; frame number printed on each tile."""
import json, pathlib, sys
import cv2
import numpy as np

W, take, out = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
ts = [float(x) for x in sys.argv[4:]]
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from timebase import TakeClock

tk = {t["take_id"]: t for t in json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]}[take]
clock = TakeClock(W, take)
rows = []
for t in ts:
    tiles = []
    for c in ("cam1", "cam2", "cam3"):
        g = float(clock.frame_at(c, t))
        f = int(round(g)) if np.isfinite(g) else -1
        cap = cv2.VideoCapture(tk["cams"][c]["file"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(f, 0))
        ok, img = cap.read()
        cap.release()
        img = cv2.resize(img, (640, 360)) if ok else np.zeros((360, 640, 3), np.uint8)
        cv2.putText(img, f"{c} f{f} t1={t:.2f}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        tiles.append(img)
    rows.append(np.hstack(tiles))
cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(out)
print("wrote", out)

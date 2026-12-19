"""Side-by-side frames of several takes per camera (rows = cameras, columns = takes), with
a fixed pixel grid drawn, to eyeball whether a phone was re-aimed between takes.
Usage: python view_compare_sheet.py WORK OUT.jpg FRAC TAKE [TAKE ...]"""
import json, pathlib, sys
import cv2
import numpy as np

W, out, frac = pathlib.Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
ids = sys.argv[4:]
tk = {t["take_id"]: t for t in json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]}
rows = []
for c in ("cam1", "cam2", "cam3"):
    tiles = []
    for i in ids:
        v = tk[i]["cams"][c]
        cap = cv2.VideoCapture(v["file"])
        cap.set(cv2.CAP_PROP_POS_MSEC, frac * v["duration_s"] * 1000)
        ok, img = cap.read()
        cap.release()
        for x in range(0, 1920, 240):
            cv2.line(img, (x, 0), (x, 1079), (0, 0, 255), 2)
        for y in range(0, 1080, 180):
            cv2.line(img, (0, y), (1919, y), (0, 0, 255), 2)
        img = cv2.resize(img, (480, 270))
        cv2.putText(img, f"{c} {i}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(img)
    rows.append(np.hstack(tiles))
cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(out)
print("wrote", out)

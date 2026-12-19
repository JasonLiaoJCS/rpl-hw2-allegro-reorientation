"""Debug sheet for the ball triangulation: at a few cam1 frames, draw the detected circle
(green) and the reprojection of the 3-view triangulated centre (red) in all three cameras.
Usage: python ball_debug_sheet.py WORK TAKE CALIB_KEY OUT.jpg f1 [f1 ...]"""
import json, pathlib, sys
import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from timebase import TakeClock
from ball_tri import tri

CAMS = ("cam1", "cam2", "cam3")
W, take, key, out = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
frames = [int(x) for x in sys.argv[5:]]
tk = {t["take_id"]: t for t in json.loads((W / "takes.json").read_text(encoding="utf-8"))["takes"]}[take]
clock = TakeClock(W, take)
cal, Z = {}, {}
sfx = "" if key == "start" else "_end"
for c in CAMS:
    j = json.loads((W / f"calib_{c}.json").read_text(encoding="utf-8"))
    R, t = np.array(j["R" + sfx]), np.array(j["t" + sfx])
    cal[c] = {"K": np.array(j["K" + sfx]), "dist": np.array(j["dist" + sfx]), "P": np.c_[R, t], "rvec": cv2.Rodrigues(R)[0], "t": t}
    Z[c] = np.load(W / "ball2d" / c / (pathlib.Path(tk["cams"][c]["name"]).stem + ".npz"))
rows = []
for f1 in frames:
    g = {"cam1": f1, **{c: int(round(float(clock.map_frame(c, f1)))) for c in ("cam2", "cam3")}}
    obs = {c: np.array([Z[c]["cx"][g[c]], Z[c]["cy"][g[c]], Z[c]["r"][g[c]]]) for c in CAMS}
    X = None
    if all(np.all(np.isfinite(o)) for o in obs.values()):
        nrm = [cv2.undistortPoints(obs[c][None, None, :2], cal[c]["K"], cal[c]["dist"]).ravel() for c in CAMS]
        X = tri(nrm, [cal[c]["P"] for c in CAMS])
    tiles = []
    for c in CAMS:
        cap = cv2.VideoCapture(tk["cams"][c]["file"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, g[c])
        ok, img = cap.read()
        cap.release()
        o = obs[c]
        if np.all(np.isfinite(o)):
            cv2.circle(img, (int(o[0]), int(o[1])), int(o[2]), (0, 255, 0), 4)
            cv2.circle(img, (int(o[0]), int(o[1])), 6, (0, 255, 0), -1)
        if X is not None:
            p = cv2.projectPoints(X[None], cal[c]["rvec"], cal[c]["t"], cal[c]["K"], cal[c]["dist"])[0].ravel()
            cv2.circle(img, (int(p[0]), int(p[1])), 12, (0, 0, 255), -1)
            # pairwise: triangulate from the other two cams and project here
            others = [k for k in CAMS if k != c]
            nrm2 = [cv2.undistortPoints(obs[k][None, None, :2], cal[k]["K"], cal[k]["dist"]).ravel() for k in others]
            X2 = tri(nrm2, [cal[k]["P"] for k in others])
            p2 = cv2.projectPoints(X2[None], cal[c]["rvec"], cal[c]["t"], cal[c]["K"], cal[c]["dist"])[0].ravel()
            cv2.drawMarker(img, (int(p2[0]), int(p2[1])), (255, 0, 255), cv2.MARKER_CROSS, 40, 5)
        img = cv2.resize(img, (640, 360))
        cv2.putText(img, f"{c} f{g[c]} sc{Z[c]['score'][g[c]]:.2f}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        tiles.append(img)
    rows.append(np.hstack(tiles))
cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(out)
print("wrote", out)

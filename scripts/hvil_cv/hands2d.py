"""Per-frame 2-D hand keypoints (MediaPipe HandLandmarker) and red sticker dots.

One NPZ per clip at  work/hands2d/<cam>/<clipstem>.npz  with

  t            (N,)        s, decoder timestamp of each frame (CAP_PROP_POS_MSEC)
  frame        (N,)        frame index in the file
  det          (N,)  bool  the chosen (right / ball) hand was found
  kp           (N,21,2)    px, MediaPipe landmark order, NaN when det is False
  kp_z         (N,21)      MediaPipe relative depth (same scale as x in px / W)
  kp_world     (N,21,3)    m, MediaPipe world landmarks (hand-centred, metric-ish)
  vis, pres    (N,21)      MediaPipe per-landmark visibility / presence (0 if the model gives none)
  in_ball      (N,21) bool keypoint falls inside the ball's image disc (possibly occluded)
  hand_score   (N,)        handedness score of the chosen hand
  hand_label   (N,)  int8  handedness label as reported: 1 Right, 0 Left, -1 none
  n_hands      (N,)  int8  hands MediaPipe returned
  other_kp     (N,21,2)    the other hand when two were found (NaN otherwise)
  ball_c, ball_r (N,2),(N,) quick colour-blob ball centre / equivalent radius, px
  dots         (N,K,4)     red dots near the hand: x, y (px), area (px^2), mean saturation; NaN padded
  meta         json string (camera, take folder, video path, fps, size, options)

Hand choice: among the returned hands, the one whose landmarks come closest to the ball
centre (in ball radii) plus a continuity term to the previous chosen wrist; the
handedness label is NOT trusted (palm-up right hands are often called "Left").

Usage:
  python hands2d.py run   [--cams cam1 cam2 cam3] [--workers 6] [--only IMG_8804 ...]
  python hands2d.py pilot VIDEO --start 5 --dur 20 [--mirror] [--det 0.5] [--crop 0]
  python hands2d.py report
"""
import argparse
import json
import os
import pathlib
import sys
import time
import traceback

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent

HVIL = HERE.parents[2] / "human_video_il"
RAW = HVIL / "raw"
WORK = HVIL / "work"
MODEL = pathlib.Path(os.environ.get("HW2_HAND_LANDMARKER", HVIL / "models" / "hand_landmarker.task"))
K_DOTS = 24
SKIP_S = 4.0          # label + pen tap at the start of each take (used only for the report)

RED_LO1, RED_HI1 = (0, 120, 90), (8, 255, 255)
RED_LO2, RED_HI2 = (168, 120, 90), (180, 255, 255)

FINGERTIPS = (4, 8, 12, 16, 20)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def take_code(folder):
    """'07_A1_逆時針_正常速度' -> 'A1'."""
    parts = folder.split("_")
    return parts[1] if len(parts) > 1 else folder


def list_clips(cams=("cam1", "cam2", "cam3")):
    out = []
    for cam in cams:
        for v in sorted((RAW / cam).rglob("*.MOV")):
            out.append((cam, v.parent.name if v.parent != RAW / cam else "", v))
    return out


def make_landmarker(det=0.5, pres=0.5, track=0.5):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision
    opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=det, min_hand_presence_confidence=pres,
        min_tracking_confidence=track)
    return mp, vision.HandLandmarker.create_from_options(opts)


BALL_YEL = ((28, 70, 90), (46, 255, 255))   # tighter than ball_track: the cam3 chair is H~24
BALL_BLUE = ((95, 90, 50), (130, 255, 255))


def quick_ball(frame, scale=0.25):
    """Ball centre and equivalent radius (convex hull of the yellow+blue blob), px. NaN if none."""
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    y = cv2.inRange(hsv, *BALL_YEL)
    m = cv2.morphologyEx(y | cv2.inRange(hsv, *BALL_BLUE), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.nan, np.nan, np.nan
    ycount = np.bincount(lab.ravel(), weights=(y.ravel() > 0), minlength=n)
    ycount[0] = 0
    best = int(np.argmax(ycount))
    if ycount[best] < 60:
        return np.nan, np.nan, np.nan
    x0, y0, w, h = st[best, :4]
    comp = (lab[y0:y0 + h, x0:x0 + w] == best).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack(cnts))
    mo = cv2.moments(hull)
    if mo["m00"] <= 0:
        return np.nan, np.nan, np.nan
    cx, cy = mo["m10"] / mo["m00"] + x0, mo["m01"] / mo["m00"] + y0
    return (cx + 0.5) / scale - 0.5, (cy + 0.5) / scale - 0.5, np.sqrt(mo["m00"] / np.pi) / scale


def red_dots(frame, centre, reach):
    """Small saturated red blobs within `reach` px of `centre` (or the whole frame).

    Returns (K_DOTS, 4): x, y, area, mean saturation, nearest to `centre` first, NaN padded."""
    H, W = frame.shape[:2]
    if centre is not None and np.all(np.isfinite(centre)):
        x0, y0 = int(max(0, centre[0] - reach)), int(max(0, centre[1] - reach))
        x1, y1 = int(min(W, centre[0] + reach)), int(min(H, centre[1] + reach))
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    roi = frame[y0:y1, x0:x1]
    out = np.full((K_DOTS, 4), np.nan, np.float32)
    if roi.size == 0:
        return out
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, RED_LO1, RED_HI1) | cv2.inRange(hsv, RED_LO2, RED_HI2)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return out
    a = st[:, cv2.CC_STAT_AREA]
    w, h = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]
    ok = (a >= 12) & (a <= 1500) & (np.maximum(w, h) <= 3.5 * np.minimum(w, h) + 2) & (a >= 0.35 * w * h)
    ok[0] = False
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return out
    ssum = np.bincount(lab.ravel(), weights=hsv[..., 1].ravel().astype(np.float64), minlength=n)
    rows = np.c_[cen[idx, 0] + x0, cen[idx, 1] + y0, a[idx], ssum[idx] / a[idx]]
    if centre is not None and np.all(np.isfinite(centre)):
        rows = rows[np.argsort((rows[:, 0] - centre[0]) ** 2 + (rows[:, 1] - centre[1]) ** 2)]
    rows = rows[:K_DOTS]
    out[:len(rows)] = rows
    return out


def plausible(xy, ball_r):
    """Reject collapsed skeletons: palm span (wrist-middle MCP, index-pinky MCP) vs ball radius."""
    span = max(np.hypot(*(xy[0] - xy[9])), np.hypot(*(xy[5] - xy[17])), np.hypot(*(xy[0] - xy[12])))
    ref = ball_r if np.isfinite(ball_r) else 80.0
    return span >= 0.6 * ref


def draw(frame, kp, dots, ball, other=None):
    vis = frame.copy()
    if other is not None and np.isfinite(other).all():
        for a, b in BONES:
            cv2.line(vis, tuple(other[a].astype(int)), tuple(other[b].astype(int)), (128, 128, 128), 2)
    if np.isfinite(ball).all():
        cv2.circle(vis, (int(ball[0]), int(ball[1])), int(ball[2]), (255, 0, 0), 2)
    if kp is not None and np.isfinite(kp).all():
        for a, b in BONES:
            cv2.line(vis, tuple(kp[a].astype(int)), tuple(kp[b].astype(int)), (0, 255, 0), 2)
        for j, p in enumerate(kp):
            c = (255, 0, 255) if j in FINGERTIPS else (0, 255, 255)
            cv2.circle(vis, tuple(p.astype(int)), 6 if j in FINGERTIPS else 3, c, -1 if j not in FINGERTIPS else 2)
    for d in dots:
        if np.isfinite(d[0]):
            cv2.drawMarker(vis, (int(d[0]), int(d[1])), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    return vis


def process(video, out_path=None, cam="", take="", start=0.0, dur=None, mirror=False, det=0.5,
            crop=0, rot=0, in_scale=1.0, debug_every=0, debug_dir=None, debug_crop=True):
    """Run the landmarker over a clip. crop>0: feed a crop of that size around the ball."""
    mp, lm = make_landmarker(det, det, det)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    rec = {k: [] for k in ("t", "frame", "det", "kp", "kp_z", "kp_world", "vis", "pres", "hand_score",
                           "hand_label", "n_hands", "other_kp", "ball_c", "ball_r", "dots", "plausible")}
    prev_wrist, last_ms, i = None, -1, 0
    crop_c = None
    t0 = time.time()
    while True:
        fi = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if dur is not None and t > start + dur:
            break
        bx, by, br = quick_ball(frame)
        ox = oy = 0
        img = frame
        if crop:
            if np.isfinite(bx):
                if crop_c is None or np.hypot(bx - crop_c[0], by - crop_c[1]) > crop * 0.12:
                    crop_c = (bx, by)
            if crop_c is not None:
                ox = int(np.clip(crop_c[0] - crop / 2, 0, max(0, W - crop)))
                oy = int(np.clip(crop_c[1] - crop / 2, 0, max(0, H - crop)))
                img = frame[oy:oy + crop, ox:ox + crop]
        hc, wc = img.shape[:2]                      # crop size before rotation
        if rot == 90:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 180:
            img = cv2.rotate(img, cv2.ROTATE_180)
        elif rot == 270:
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if mirror:
            img = img[:, ::-1]
        h, w = img.shape[:2]                        # landmarks are normalised: scale back with w, h
        if in_scale != 1.0:
            img = cv2.resize(img, None, fx=in_scale, fy=in_scale, interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ms = max(int(round(t * 1000)), last_ms + 1)
        last_ms = ms
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
        hands = []
        for k, lms in enumerate(res.hand_landmarks):
            xy = np.array([[p.x, p.y] for p in lms], np.float64) * [w, h]
            wl = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[k]])
            if mirror:
                xy[:, 0] = w - 1 - xy[:, 0]
                wl[:, 0] *= -1
            # undo the rotation: map rotated-image pixels back to the crop
            if rot == 90:      # (x,y) -> (hc-1-y, x)
                xy = np.c_[xy[:, 1], hc - 1 - xy[:, 0]]
                wl = np.c_[wl[:, 1], -wl[:, 0], wl[:, 2]]
            elif rot == 180:
                xy = np.c_[wc - 1 - xy[:, 0], hc - 1 - xy[:, 1]]
                wl = np.c_[-wl[:, 0], -wl[:, 1], wl[:, 2]]
            elif rot == 270:   # (x,y) -> (y, wc-1-x)
                xy = np.c_[wc - 1 - xy[:, 1], xy[:, 0]]
                wl = np.c_[-wl[:, 1], wl[:, 0], wl[:, 2]]
            xy += [ox, oy]
            z = np.array([p.z for p in lms]) * w
            vv = np.array([p.visibility or 0.0 for p in lms])
            pp = np.array([p.presence or 0.0 for p in lms])
            cat = res.handedness[k][0]
            lab = 1 if cat.category_name == "Right" else 0
            if mirror:
                lab = 1 - lab
            hands.append(dict(xy=xy, z=z, vis=vv, pres=pp, world=wl, score=cat.score, label=lab,
                              ok=plausible(xy, br)))
        chosen = other = None
        if hands:
            def cost(hd):
                c = 0.0 if hd["ok"] else 100.0
                if np.isfinite(bx):
                    c += np.min(np.hypot(hd["xy"][:, 0] - bx, hd["xy"][:, 1] - by)) / max(br, 1.0)
                if prev_wrist is not None:
                    c += 0.5 * np.hypot(*(hd["xy"][0] - prev_wrist)) / max(br if np.isfinite(br) else 80, 1.0)
                return c
            order = sorted(range(len(hands)), key=lambda k: cost(hands[k]))
            chosen = hands[order[0]]
            other = hands[order[1]] if len(hands) > 1 else None
            prev_wrist = chosen["xy"][0]
        nan21 = np.full((21, 2), np.nan)
        rec["t"].append(t)
        rec["frame"].append(fi)
        rec["det"].append(chosen is not None)
        rec["plausible"].append(chosen is not None and chosen["ok"])
        rec["kp"].append(chosen["xy"] if chosen else nan21)
        rec["kp_z"].append(chosen["z"] if chosen else np.full(21, np.nan))
        rec["kp_world"].append(chosen["world"] if chosen else np.full((21, 3), np.nan))
        rec["vis"].append(chosen["vis"] if chosen else np.zeros(21))
        rec["pres"].append(chosen["pres"] if chosen else np.zeros(21))
        rec["hand_score"].append(chosen["score"] if chosen else np.nan)
        rec["hand_label"].append(chosen["label"] if chosen else -1)
        rec["n_hands"].append(len(hands))
        rec["other_kp"].append(other["xy"] if other else nan21)
        rec["ball_c"].append((bx, by))
        rec["ball_r"].append(br)
        centre = chosen["xy"].mean(0) if chosen else (np.array([bx, by]) if np.isfinite(bx) else None)
        reach = 4.5 * (br if np.isfinite(br) else 90)
        dots = red_dots(frame, centre, reach)
        rec["dots"].append(dots)
        if debug_every and i % debug_every == 0 and debug_dir is not None:
            ball = np.array([bx, by, br])
            vis = draw(frame, chosen["xy"] if chosen else None, dots, ball, other["xy"] if other else None)
            if debug_crop and centre is not None:
                s = int(max(4.0 * (br if np.isfinite(br) else 90), 300))
                cx_, cy_ = centre
                x0, y0 = int(np.clip(cx_ - s, 0, W - 1)), int(np.clip(cy_ - s, 0, H - 1))
                vis = vis[y0:int(min(H, cy_ + s)), x0:int(min(W, cx_ + s))]
            txt = f"{cam} {take} {pathlib.Path(video).stem} t={t:.2f} det={chosen is not None} n={len(hands)}"
            cv2.putText(vis, txt, (8, 24), 0, 0.6, (255, 255, 255), 2)
            p = pathlib.Path(debug_dir) / f"{cam}_{pathlib.Path(video).stem}_{fi:05d}.jpg"
            cv2.imencode(".jpg", vis)[1].tofile(str(p))
        i += 1
    cap.release()
    lm.close()
    arr = {k: np.asarray(v) for k, v in rec.items()}
    for k in ("kp", "kp_z", "kp_world", "vis", "pres", "other_kp", "ball_c", "ball_r", "dots", "hand_score"):
        arr[k] = arr[k].astype(np.float32)
    arr["t"] = arr["t"].astype(np.float64)
    arr["det"] = arr["det"].astype(bool)
    arr["plausible"] = arr["plausible"].astype(bool)
    arr["hand_label"] = arr["hand_label"].astype(np.int8)
    arr["n_hands"] = arr["n_hands"].astype(np.int8)
    br = arr["ball_r"][:, None]
    d = np.hypot(arr["kp"][..., 0] - arr["ball_c"][:, None, 0], arr["kp"][..., 1] - arr["ball_c"][:, None, 1])
    with np.errstate(invalid="ignore"):
        arr["in_ball"] = d < 0.95 * br
    meta = dict(cam=cam, take=take, video=str(video), fps=fps, width=W, height=H, mirror=mirror, det_conf=det,
                crop=crop, rot=rot, in_scale=in_scale, start=start, model=str(MODEL), seconds=time.time() - t0, skip_s_for_report=SKIP_S)
    arr["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
    if out_path is not None:
        out_path = pathlib.Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arr)
        os.replace(tmp, out_path)
    return arr, meta


def summary(arr, skip=SKIP_S):
    t = arr["t"]
    act = t >= (t[0] + skip)
    ball = np.isfinite(arr["ball_r"]) & act
    det = arr["det"]
    ok = arr["plausible"] if "plausible" in arr else det
    return dict(n=int(act.sum()), det=float(det[act].mean()) if act.any() else np.nan,
                ok=float(ok[act].mean()) if act.any() else np.nan,
                ok_ball=float(ok[ball].mean()) if ball.any() else np.nan,
                det_ball=float(det[ball].mean()) if ball.any() else np.nan, n_ball=int(ball.sum()),
                n_frames=int(len(t)),
                two_hands=float((arr["n_hands"][act] >= 2).mean()) if act.any() else np.nan,
                label_right=float((arr["hand_label"][act & det] == 1).mean()) if (act & det).any() else np.nan)


def _job(args):
    cam, take, video, opts = args
    out = WORK / "hands2d" / cam / f"{video.stem}.npz"
    if out.exists() and not opts.get("force"):
        return cam, take, video.stem, "skip", None
    cv2.setNumThreads(1)
    try:
        dbg_dir = WORK / "hands2d_debug" / "all"
        dbg_dir.mkdir(parents=True, exist_ok=True)
        arr, meta = process(video, out, cam=cam, take=take, mirror=opts["mirror"], det=opts["det"],
                            crop=opts["crop"], rot=opts["rot"].get(cam, 0), in_scale=opts["in_scale"], debug_every=opts["debug_every"], debug_dir=dbg_dir)
        return cam, take, video.stem, "ok", dict(summary(arr), sec=meta["seconds"])
    except Exception:
        return cam, take, video.stem, "error", traceback.format_exc()


def cmd_run(a):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    clips = [c for c in list_clips(a.cams) if not a.only or c[2].stem in a.only]
    calib = ("C0a", "C0b", "C1", "C2")
    clips.sort(key=lambda c: (take_code(c[1]) in calib, c[1], c[0]))
    opts = dict(mirror=a.mirror, det=a.det, crop=a.crop, rot=json.loads(a.rot), in_scale=a.in_scale, debug_every=a.debug_every, force=a.force)
    log = WORK / "hands2d" / "run_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(clips)} clips, {a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_job, (c[0], c[1], c[2], opts)) for c in clips]
        for k, f in enumerate(as_completed(futs)):
            cam, take, stem, st, info = f.result()
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(cam=cam, take=take, clip=stem, status=st, info=info), ensure_ascii=False) + "\n")
            print(f"[{k + 1}/{len(clips)} {time.time() - t0:.0f}s] {cam} {take} {stem} {st} "
                  f"{info if st != 'error' else info.splitlines()[-1]}", flush=True)


def load_takes():
    p = WORK / "takes.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def cmd_report(a):
    rows = []
    for p in sorted((WORK / "hands2d").glob("cam*/*.npz")):
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        arr = {k: z[k] for k in ("t", "det", "plausible", "ball_r", "n_hands", "hand_label", "in_ball", "dots")}
        s = summary(arr)
        act = arr["t"] >= arr["t"][0] + SKIP_S
        d = arr["plausible"] & act
        tips = np.array(FINGERTIPS)
        s["tip_in_ball"] = float(arr["in_ball"][d][:, tips].mean()) if d.any() else np.nan
        s["dots_med"] = float(np.median(np.isfinite(arr["dots"][act, :, 0]).sum(1))) if act.any() else np.nan
        rows.append(dict(cam=meta["cam"], take=meta["take"], code=take_code(meta["take"]), clip=p.stem, **s))
    out = WORK / "hands2d" / "detection_report.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    def agg(sel, key="ok"):
        n = sum(r["n"] for r in sel)
        nb = sum(r["n_ball"] for r in sel)
        return (n, sum(r[key] * r["n"] for r in sel if r["n"]) / max(n, 1),
                sum(r[key + "_ball"] * r["n_ball"] for r in sel if r["n_ball"]) / max(nb, 1))
    hand_codes = lambda r: r["code"][0] in "ABDEF" or r["code"] in ("C3", "C4")
    lines = ["# hands2d detection rates",
             "", "Frames after the first %.0f s of each clip. 'raw' = MediaPipe returned a hand; 'ok' = the chosen" % SKIP_S,
             "hand also passes the palm-span plausibility check; 'ball visible' = the ball colour blob was found.",
             "Hand takes = A*, B*, D*, E*, F*, C3, C4 (calibration clips C0a/C0b/C1/C2 excluded).", "",
             "| camera | frames | raw | ok | ok (ball visible) |", "|---|---:|---:|---:|---:|"]
    for cam in ("cam1", "cam2", "cam3"):
        sel = [r for r in rows if r["cam"] == cam and hand_codes(r)]
        n, r1, _ = agg(sel, "det")
        _, r2, r3 = agg(sel, "ok")
        lines.append(f"| {cam} | {n} | {r1:.1%} | {r2:.1%} | {r3:.1%} |")
    codes = sorted({r["code"] for r in rows}, key=lambda c: (c[0], c))
    lines += ["", "| take type | cam1 | cam2 | cam3 |", "|---|---:|---:|---:|"]
    for c in codes:
        cells = []
        for cam in ("cam1", "cam2", "cam3"):
            sel = [r for r in rows if r["cam"] == cam and r["code"] == c]
            cells.append(f"{agg(sel)[1]:.1%}" if sel else "-")  # 'ok' rate
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    (WORK / "hands2d" / "detection_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def cmd_pilot(a):
    dbg = pathlib.Path(a.debug_dir) if a.debug_dir else None
    if dbg:
        dbg.mkdir(parents=True, exist_ok=True)
    arr, meta = process(a.video, None, cam=a.tag, start=a.start, dur=a.dur, mirror=a.mirror, det=a.det,
                        crop=a.crop, rot=a.rot, in_scale=a.in_scale, debug_every=a.debug_every, debug_dir=dbg)
    s = summary(arr, skip=0)
    print(json.dumps(dict(tag=a.tag, mirror=a.mirror, det_conf=a.det, crop=a.crop, rot=a.rot, in_scale=a.in_scale, frames=len(arr["t"]),
                          ms_per_frame=1000 * meta["seconds"] / max(1, len(arr["t"])), **s)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cams", nargs="+", default=["cam1", "cam2", "cam3"])
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--only", nargs="*")
    r.add_argument("--mirror", action="store_true")
    r.add_argument("--det", type=float, default=0.5)
    r.add_argument("--crop", type=int, default=0)
    r.add_argument("--in-scale", type=float, default=1.0)
    r.add_argument("--rot", default="{}", help='JSON per camera, e.g. {"cam1": 180}')
    r.add_argument("--debug-every", type=int, default=0)
    r.add_argument("--force", action="store_true")
    p = sub.add_parser("pilot")
    p.add_argument("video")
    p.add_argument("--tag", default="")
    p.add_argument("--start", type=float, default=5)
    p.add_argument("--dur", type=float, default=20)
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--det", type=float, default=0.5)
    p.add_argument("--crop", type=int, default=0)
    p.add_argument("--in-scale", type=float, default=1.0)
    p.add_argument("--rot", type=int, default=0, choices=[0, 90, 180, 270])
    p.add_argument("--debug-every", type=int, default=0)
    p.add_argument("--debug-dir")
    sub.add_parser("report")
    a = ap.parse_args()
    {"run": cmd_run, "pilot": cmd_pilot, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

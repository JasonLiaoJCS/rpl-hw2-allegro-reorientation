"""Fine time sync of the three phones per take from the pen-tap click.

For each clip: extract the first WIN seconds of audio (mono, 48 kHz) with ffmpeg,
high-pass (> 2 kHz), build a 1 ms onset function (positive slope of log energy).
1) Global lag (the stored result): cross-correlate camX vs cam1 onset functions over the
   whole WIN window (pen tap dominates; speech/handling sounds add support), lag restricted
   to the creation-time difference +- SEARCH s (creationdate has 1 s resolution); sub-ms by
   parabolic interpolation. Low-confidence pairs retry a > 300 Hz band, then are rescued via
   the other camera (cam1->camY + camY->camX) when that path is confident.
2) Checks: (a) closure, direct cam2->cam3 lag vs difference of the two cam1 lags;
   (b) click: strongest cam1 onset in the first CLICK_WIN s with matching onsets in the other
   cams; a +-0.25 s envelope window around it is re-matched and its difference to the
   global lag is stored.
Result per take and cam: delta_s = t_event(camX file) - t_event(cam1 file), so
camX frame = cam1 frame + delta_s * fps. Fallback when no click: creation-time delta.

Usage: python sync_audio.py takes.json --out sync.json [--workers 6]
"""
import argparse, json, pathlib, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import signal

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
SR = 48000
WIN = 25.0
SEARCH = 3.0
CLICK_WIN = 15.0
HOP = 48  # 1 ms
RATIO_OK = 1.3  # best / second-best xcorr peak needed to trust a lag


def stream_starts(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "stream=codec_type,start_time", "-of", "json", path],
                         capture_output=True, text=True, encoding="utf-8")
    st = {}
    for s in json.loads(out.stdout)["streams"]:
        if s["codec_type"] in ("audio", "video") and s["codec_type"] not in st:
            st[s["codec_type"]] = float(s.get("start_time", 0))
    return st


def load_audio(path):
    p = subprocess.run([FFMPEG, "-v", "error", "-t", str(WIN), "-i", path, "-vn", "-ac", "1", "-ar", str(SR),
                        "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(p.stdout, np.float32).astype(np.float64)


def onset(x, hp=2000):
    sos = signal.butter(4, hp, "highpass", fs=SR, output="sos")
    y = signal.sosfiltfilt(sos, x)
    n = len(y) // HOP
    e = np.sqrt(np.mean(y[: n * HOP].reshape(n, HOP) ** 2, axis=1)) + 1e-7
    le = 20 * np.log10(e)
    env = e / np.median(e)
    d = np.maximum(np.diff(le, prepend=le[0]), 0)
    return d, env


def work(path):
    x = load_audio(path)
    d, env = onset(x)
    d_lf, _ = onset(x, 300)
    return {"path": path, "onset": d, "onset_lf": d_lf, "env": env, "starts": stream_starts(path)}


def xcorr_lag(a, b, lo, hi):
    """lag L (samples) maximising sum a[t] b[t+L] for L in [lo, hi]."""
    best, bl = -np.inf, 0
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    full = signal.correlate(b, a, mode="full", method="fft")  # index k -> lag k-(len(a)-1)
    lags = np.arange(-(len(a) - 1), len(b))
    m = (lags >= lo) & (lags <= hi)
    k = np.argmax(full[m])
    sc = full[m]
    peak = sc[k]
    # second-best peak outside +-20 ms, for confidence
    mask = np.abs(lags[m] - lags[m][k]) > 20
    second = sc[mask].max() if mask.any() else 0
    sub = 0.0
    if 0 < k < len(sc) - 1:
        y0, y1, y2 = sc[k - 1], sc[k], sc[k + 1]
        den = y0 - 2 * y1 + y2
        sub = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return lags[m][k] + sub, peak / len(a), (peak / second if second > 0 else np.inf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("takes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    takes = json.loads(pathlib.Path(a.takes).read_text(encoding="utf-8"))["takes"]
    paths = sorted({c["file"] for t in takes for c in t["cams"].values()})
    with ProcessPoolExecutor(a.workers) as ex:
        res = {r["path"]: r for r in ex.map(work, paths)}
    out, spreads, fails = [], [], []
    for t in takes:
        c1 = t["cams"]["cam1"]
        r1 = res[c1["file"]]
        rec = {"take_id": t["take_id"], "fps": c1["fps"], "cams": {"cam1": {"delta_s": 0.0, "delta_frames": 0.0, "method": "reference"}}}
        n1 = int(CLICK_WIN * 1000)
        # candidate clicks in cam1: top onsets in first CLICK_WIN s
        d1 = r1["onset"][:n1]
        cand = signal.find_peaks(d1, distance=200)[0]
        cand = cand[np.argsort(d1[cand])[::-1][:8]]
        lags = {}
        for cam in ("cam2", "cam3"):
            if cam not in t["cams"]:
                continue
            cx = t["cams"][cam]
            rx = res[cx["file"]]
            ct = -(cx["start_epoch"] - c1["start_epoch"])  # expected delta (s)
            lo, hi = int((ct - SEARCH) * 1000), int((ct + SEARCH) * 1000)
            L, score, ratio = xcorr_lag(r1["onset"], rx["onset"], lo, hi)
            route = "direct"
            if ratio < RATIO_OK:  # try the broadband (> 300 Hz) onset function
                L2, s2, r2 = xcorr_lag(r1["onset_lf"], rx["onset_lf"], lo, hi)
                if r2 > ratio:
                    L, score, ratio, route = L2, s2, r2, "lowband"
            lags[cam] = [L, score, ratio, ct, route]
        # direct cam2 -> cam3 lag: closure check, and rescue of a low-confidence pair
        if len(lags) == 2:
            o2, o3 = res[t["cams"]["cam2"]["file"]]["onset"], res[t["cams"]["cam3"]["file"]]["onset"]
            e23 = (lags["cam3"][3] - lags["cam2"][3]) * 1000
            L23, _, r23 = xcorr_lag(o2, o3, int(e23 - SEARCH * 1000), int(e23 + SEARCH * 1000))
            rec["cam2_to_cam3_direct_s"] = L23 / 1000.0
            rec["cam2_to_cam3_ratio"] = float(r23)
            rec["closure_ms"] = float(L23 - (lags["cam3"][0] - lags["cam2"][0]))
            for bad, good, sgn in (("cam2", "cam3", -1), ("cam3", "cam2", +1)):
                if lags[bad][2] < RATIO_OK and lags[good][2] >= RATIO_OK and r23 >= RATIO_OK:
                    lags[bad][0] = lags[good][0] + sgn * L23
                    lags[bad][2] = min(lags[good][2], r23)
                    lags[bad][4] = f"via_{good}"
                    rec["closure_ms"] = None
        # pick the click: strongest cam1 onset that has strong partners in all cams at the global lag
        click = None
        for p in cand:
            ok = True
            for cam, (L, *_r) in lags.items():
                dx = res[t["cams"][cam]["file"]]["onset"]
                q = int(round(p + L))
                if q - 30 < 0 or q + 30 >= len(dx) or dx[q - 30:q + 31].max() < 0.3 * d1[p]:
                    ok = False
            if ok:
                click = int(p)
                break
        rec["click_cam1_s"] = None if click is None else click / 1000.0
        for cam, (L, score, ratio, ct, route) in lags.items():
            rx = res[t["cams"][cam]["file"]]
            method = "audio_xcorr" if route == "direct" else f"audio_xcorr_{route}"
            Lf = None
            if click is not None:  # independent check: local envelope match around the pen tap
                w = 250
                a1 = r1["env"][max(0, click - w): click + w]
                q = int(round(click + L))
                ax = rx["env"][max(0, q - w - 40): q + w + 40]
                if len(a1) == 2 * w and len(ax) == 2 * w + 80:
                    Ll, sc2, _ = xcorr_lag(np.log(a1), np.log(ax), 0, 80)
                    Lf = q - w - 40 + Ll - (click - w)
            # video-vs-audio stream start offsets inside each file
            av1 = r1["starts"].get("audio", 0) - r1["starts"].get("video", 0)
            avx = rx["starts"].get("audio", 0) - rx["starts"].get("video", 0)
            delta = L / 1000.0 + (avx - av1)  # convert audio-time delta into video-time delta
            good = ratio >= RATIO_OK and abs(delta - ct) < SEARCH - 0.05
            if not good:
                method = "creation_time_fallback"
                delta = ct
                fails.append(f"{t['take_id']}:{cam} (xcorr peak ratio {ratio:.2f})")
            rec["cams"][cam] = {"delta_s": delta, "delta_frames": delta * c1["fps"], "method": method,
                                "creation_delta_s": ct, "xcorr_peak_ratio": float(ratio), "xcorr_score": float(score),
                                "coarse_delta_s": L / 1000.0, "audio_minus_video_start_s": avx}
            if Lf is not None:
                rec["cams"][cam]["click_window_minus_global_ms"] = float(Lf - L)
        if click is None:
            rec["note"] = "no common click found in first 15 s; delta from whole-window xcorr"
        out.append(rec)
        ds = [v["delta_s"] - v.get("creation_delta_s", 0) for k, v in rec["cams"].items() if k != "cam1"]
        print(f"{t['take_id']:<12} click {rec['click_cam1_s']}  " + "  ".join(
            f"{k}: d={v['delta_s']:+.4f}s ({v['delta_frames']:+.2f}f) ct={v.get('creation_delta_s', 0):+.0f} r={v.get('xcorr_peak_ratio', 0):.2f} {v['method']}"
            for k, v in rec["cams"].items() if k != "cam1"), flush=True)
    summary = {"n_takes": len(out), "fallbacks": fails,
               "no_click": [r["take_id"] for r in out if r["click_cam1_s"] is None]}
    cl = np.array([abs(r["closure_ms"]) for r in out if r.get("closure_ms") is not None])
    summary["closure_abs_ms"] = {"median": float(np.median(cl)), "p90": float(np.percentile(cl, 90)), "max": float(cl.max()), "n": int(len(cl)),
                                 "over_8ms": [r["take_id"] for r in out if r.get("closure_ms") is not None and abs(r["closure_ms"]) > 8]}
    cw = np.array([abs(v["click_window_minus_global_ms"]) for r in out for v in r["cams"].values() if "click_window_minus_global_ms" in v])
    summary["click_window_minus_global_abs_ms"] = {"median": float(np.median(cw)), "p90": float(np.percentile(cw, 90)), "max": float(cw.max()),
                                                   "over_8ms": [f"{r['take_id']}:{k}" for r in out for k, v in r["cams"].items()
                                                                if abs(v.get("click_window_minus_global_ms", 0)) > 8]}
    summary["methods"] = {}
    for r in out:
        for k, v in r["cams"].items():
            summary["methods"][v["method"]] = summary["methods"].get(v["method"], 0) + 1
    for cam in ("cam2", "cam3"):
        v = np.array([r["cams"][cam]["delta_s"] - r["cams"][cam]["creation_delta_s"] for r in out])
        summary[f"{cam}_audio_minus_creation_s"] = {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())}
    conv = ("delta_s = t_event in camX file - t_event in cam1 file (seconds, file presentation time). "
            "Use per-frame PTS (timebase.py, work/pts/<cam>_<stem>.npy): t_camX = PTS_camX[fX] = PTS_cam1[f1] + delta_s. "
            "delta_frames = delta_s * 59.94 is only valid near the start of a clip: frame intervals differ from nominal by up to "
            "~540 ppm (cam1/cam3), i.e. 1-2 frames of drift over 60-95 s.")
    pathlib.Path(a.out).write_text(json.dumps({"convention": conv,
                                               "summary": summary, "takes": out}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

"""Build the take table: match the same take across the three phones.

For every clip in raw/cam{1,2,3}/<NN_code_desc>/ read (ffprobe) the QuickTime
creationdate (local capture start, 1 s resolution), duration, frame rate and frame
count. Within each folder clips are sorted by start time and matched across phones
by order; a take is flagged if its start times differ by > 10 s or the per-folder
counts differ (then matching falls back to nearest start time against cam1).

Usage: python make_takes.py RAW_DIR --out takes.json
"""
import argparse, datetime as dt, json, pathlib, subprocess, sys

FFPROBE = "ffprobe"
CAMS = ("cam1", "cam2", "cam3")


def probe(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "format_tags=com.apple.quicktime.creationdate,com.apple.quicktime.model:"
                          "stream=r_frame_rate,nb_frames,duration:format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True, encoding="utf-8")
    j = json.loads(out.stdout)
    s = j["streams"][0]
    tags = j["format"].get("tags", {})
    num, den = map(int, s["r_frame_rate"].split("/"))
    cd = tags.get("com.apple.quicktime.creationdate")
    t0 = dt.datetime.strptime(cd, "%Y-%m-%dT%H:%M:%S%z") if cd else None
    return {"file": str(path), "name": path.name, "model": tags.get("com.apple.quicktime.model"),
            "creationdate": cd, "start_epoch": t0.timestamp() if t0 else None,
            "duration_s": float(s.get("duration") or j["format"]["duration"]),
            "fps": num / den, "nb_frames": int(s.get("nb_frames", 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raw = pathlib.Path(a.raw).resolve()
    clips = {}
    for cam in CAMS:
        for f in sorted((raw / cam).rglob("*")):
            if f.suffix.lower() in (".mov", ".mp4"):
                folder = f.parent.name if f.parent != raw / cam else "_root"
                clips.setdefault(folder, {}).setdefault(cam, []).append(probe(f))
    takes, problems = [], []
    for folder in sorted(clips):
        per = {c: sorted(clips[folder].get(c, []), key=lambda r: r["start_epoch"] or 0) for c in CAMS}
        counts = {c: len(per[c]) for c in CAMS}
        code = folder.split("_")[1] if "_" in folder else folder
        n = max(counts.values())
        count_ok = len(set(counts.values())) == 1
        if not count_ok:
            problems.append(f"{folder}: clip counts differ {counts}")
        for i in range(n):
            rec = {"folder": folder, "code": code, "index": i + 1, "cams": {}, "flags": []}
            ref = per["cam1"][i] if i < counts["cam1"] else None
            for c in CAMS:
                if count_ok:
                    r = per[c][i] if i < counts[c] else None
                else:  # nearest start time to cam1's clip
                    cand = per[c]
                    r = min(cand, key=lambda q: abs(q["start_epoch"] - ref["start_epoch"])) if (cand and ref) else None
                if r is None:
                    rec["flags"].append(f"missing {c}")
                    continue
                rec["cams"][c] = {k: r[k] for k in ("name", "file", "model", "creationdate", "start_epoch", "duration_s", "fps", "nb_frames")}
            st = [v["start_epoch"] for v in rec["cams"].values()]
            if len(st) >= 2:
                rec["start_spread_s"] = max(st) - min(st)
                if rec["start_spread_s"] > 10:
                    rec["flags"].append(f"start times differ by {rec['start_spread_s']:.0f} s")
            if not count_ok:
                rec["flags"].append("folder clip counts differ; matched by nearest start time")
            for c, v in rec["cams"].items():
                if "cam1" in rec["cams"] and c != "cam1":
                    v["start_minus_cam1_s"] = v["start_epoch"] - rec["cams"]["cam1"]["start_epoch"]
            rec["take_id"] = f"{folder.split('_')[0]}_{code}_{i + 1}"
            takes.append(rec)
    takes.sort(key=lambda r: r["cams"].get("cam1", next(iter(r["cams"].values())))["start_epoch"])
    out = {"n_takes": len(takes), "problems": problems, "takes": takes}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(takes)} takes; problems: {problems}")
    for t in takes:
        c = t["cams"]
        s = " ".join(f"{k}:{v['name']}({v.get('start_minus_cam1_s', 0):+.0f}s,{v['duration_s']:.1f}s)" for k, v in c.items())
        print(f"{t['take_id']:<14} {s} {';'.join(t['flags'])}")


if __name__ == "__main__":
    main()

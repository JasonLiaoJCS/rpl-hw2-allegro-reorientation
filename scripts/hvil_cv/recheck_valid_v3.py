import json, pathlib, shutil, sys
import numpy as np
src = pathlib.Path(sys.argv[1]); dst = pathlib.Path(sys.argv[2])
dst.mkdir(exist_ok=False); (dst / "aux").mkdir()
z = np.load(src / "aux" / "07_A1_1_aux.npz"); print("aux keys", list(z.keys()))
tot_before = tot_after = 0; changed = {}
for f in sorted(src.glob("*.npz")):
    d = dict(np.load(f)); a = np.load(src / "aux" / f"{f.stem}_aux.npz")
    E = a["tip_err_v3"]
    ok = np.nanmax(np.nan_to_num(E, nan=1.0), 1) < 0.03
    v0 = d["valid"].astype(bool); v1 = v0 & ok
    tot_before += int(v0.sum()); tot_after += int(v1.sum())
    if (v0 != v1).any(): changed[f.stem] = int((v0 & ~v1).sum())
    d["valid"] = v1
    np.savez(dst / f.name, **d)
    shutil.copy2(src / "aux" / f"{f.stem}_aux.npz", dst / "aux" / f"{f.stem}_aux.npz")
m = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
m["valid_recheck_after_refine"] = dict(rule="valid &= max fingertip error after refine < MAX_TIP_ERR (0.03 m); copy of takes_v3, no re-solve, no extra low-pass",
    valid_before=tot_before, valid_after=tot_after, frames_removed_by_take=changed)
(dst / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(m["valid_recheck_after_refine"], indent=1))

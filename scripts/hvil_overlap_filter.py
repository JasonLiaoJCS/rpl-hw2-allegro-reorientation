"""Keep replay-verified human states whose deepest hand-ball overlap is <= 3 mm, then build the
H1 reset cache from them (registered rule for H1-v3, outline section 7, 2026-11-13 03:30 (c)).

The overlap is measured exactly like the replay gate: same reset (joint targets = joint angles,
zero velocity), mj_forward, deepest penetration over hand-ball contacts. The cache uses the same
mixing as `state_demonstrations.mixed_grasp_cache` (official x 3 + demo tiled, 25% demo).

Usage (WSL): python scripts/hvil_overlap_filter.py --config CFG --prepared DIR --output NEWDIR --seed 1
Refuses an existing output directory.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from hw2_dexhand.student.state_demonstrations import mixed_grasp_cache
from hw2_dexhand.student.video_demonstrations import contract
from hw2_dexhand.tasks.allegro_inhand.terms.events import load_grasp_cache

LIMIT_M = 0.003


def deepest_overlap_mm(rows, model_file, setup):
    model = mujoco.MjModel.from_xml_path(str(model_file))
    model.opt.timestep = setup["sim_dt_s"]
    data = mujoco.MjData(model)
    key = model.key("home").id
    qpos_ids = np.array([model.joint(n).qposadr[0] for n in setup["joint_names"]])
    control_ids = np.array([model.actuator_trnid[:, 0].tolist().index(model.joint(n).id)
                            for n in setup["joint_names"]])
    ball_geom = model.geom("object").id
    b0 = model.jnt_qposadr[model.body("object").jntadr[0]]
    lo, hi = np.asarray(setup["joint_limits_rad"]).T
    out = np.zeros(len(rows))
    for i, row in enumerate(rows):
        q = row[:16].clip(lo, hi)
        mujoco.mj_resetDataKeyframe(model, data, key)
        data.qvel.fill(0)
        data.qpos[qpos_ids] = q
        data.qpos[b0:b0 + 7] = row[16:]
        data.ctrl[control_ids] = q
        mujoco.mj_forward(model, data)
        geoms = data.contact.geom[:data.ncon]
        contact, side = np.nonzero(geoms == ball_geom)
        contact = contact[model.geom_bodyid[geoms[contact, 1 - side]] != 0]
        out[i] = max(0.0, -1000 * data.contact.dist[contact].min()) if len(contact) else 0.0
    return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--prepared", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    cfg, setup = contract("so3_absolute/ball", a.config)
    verified = np.load(a.prepared / "verified_states.npy")
    depth = deepest_overlap_mm(verified.astype(np.float64), cfg.env.scene.model_file, setup)
    keep = depth <= 1000 * LIMIT_M
    kept = verified[keep]
    official = load_grasp_cache(cfg.env.events.reset_from_grasp_cache.params.cache_path)
    cache = mixed_grasp_cache(np.asarray(official, dtype=np.float32), kept, a.seed)
    a.output.mkdir(parents=True, exist_ok=False)
    np.save(a.output / "verified_states_le3mm.npy", kept)
    np.save(a.output / "reset_cache.npy", cache)
    np.save(a.output / "overlap_mm.npy", depth)
    pc = lambda x: [round(float(v), 2) for v in np.percentile(x, (5, 25, 50, 75, 95))]
    manifest = dict(
        rule="replay-verified AND deepest hand-ball overlap <= 3 mm; cache = official x3 + demo (25%)",
        source=str(a.prepared), source_verified_sha256=sha(a.prepared / "verified_states.npy"),
        config_sha256=sha(a.config), seed=a.seed,
        verified=int(len(verified)), kept=int(keep.sum()), kept_fraction=round(float(keep.mean()), 4),
        overlap_mm_p5_25_50_75_95_all=pc(depth), overlap_mm_p5_25_50_75_95_kept=pc(depth[keep]),
        frac_overlap_gt_1mm=round(float((depth > 1).mean()), 4),
        cache_rows=int(len(cache)), demo_rows=int(len(cache) - 3 * len(official)),
        artifacts={n: sha(a.output / n) for n in ("verified_states_le3mm.npy", "reset_cache.npy",
                                                   "overlap_mm.npy")})
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

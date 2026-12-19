"""Prepare a mixed reset cache and state pairs from retargeted Allegro NPZ takes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import torch

from hw2_dexhand.student.distill import atomic_save, sha256
from hw2_dexhand.student.motion_prior_ppo import (
    RELATIVE_FORMAT, RELATIVE_PAIR_WIDTH, motion_features, relative_motion_pair,
)
from hw2_dexhand.student.video_demonstrations import contract, read_take, resample
from hw2_dexhand.tasks.allegro_inhand.quaternion import quat_mul
from hw2_dexhand.tasks.allegro_inhand.terms.events import load_grasp_cache


def control_segments(path, dt):
    t, q, pos, rot, valid = read_take(path)
    breaks = np.flatnonzero((np.diff(t) > 2 * dt) | ~valid[1:] | ~valid[:-1]) + 1
    for ids in np.split(np.arange(len(t)), breaks):
        if not valid[ids[0]] or len(ids) < 2:
            continue
        count = int(np.floor((t[ids[-1]] - t[ids[0]]) / dt + 1e-7)) + 1
        if count >= 2:
            times = t[ids[0]] + dt * np.arange(count)
            yield resample(t[ids], np.concatenate((q[ids], pos[ids]), axis=1), rot[ids], times)


def mixed_grasp_cache(official, verified, seed):
    """One quarter of resets draw evenly from the verified state bank."""
    if not len(verified):
        raise ValueError("No demonstration pose survived the reset replay")
    rng = np.random.default_rng(seed)
    repeats, extra = divmod(len(official), len(verified))
    demo = np.concatenate((np.tile(verified, (repeats, 1)),
                           verified[rng.choice(len(verified), size=extra, replace=False)]))
    return np.concatenate((official, official, official, demo)).astype(np.float32, copy=False)


def replay_filter(rows, model_file, setup, z_threshold):
    """Hold each candidate for three controls and record the first failed check."""
    model = mujoco.MjModel.from_xml_path(str(model_file))
    model.opt.timestep = setup["sim_dt_s"]
    data = mujoco.MjData(model)
    key = model.key("home").id
    qpos_ids = np.array([model.joint(name).qposadr[0] for name in setup["joint_names"]])
    control_ids = np.array([model.actuator_trnid[:, 0].tolist().index(model.joint(name).id)
                            for name in setup["joint_names"]])
    ball_geom = model.geom("object").id
    ball_joint = model.body("object").jntadr[0]
    ball_start = model.jnt_qposadr[ball_joint]
    ball_qpos = slice(ball_start, ball_start + 7)
    lo, hi = np.asarray(setup["joint_limits_rad"]).T
    def hand_contacts():
        geoms = data.contact.geom[:data.ncon]
        contact, side = np.nonzero(geoms == ball_geom)
        return contact[model.geom_bodyid[geoms[contact, 1 - side]] != 0]

    kept, outcomes = [], []
    for row in rows:
        reason = None
        if np.any(row[:16] < lo - .01) or np.any(row[:16] > hi + .01):
            reason = "joint_limit"
        elif row[18] < z_threshold:
            reason = "initial_below_drop_height"
        if reason:
            outcomes.append({"reason": reason})
            continue
        q = row[:16].clip(lo, hi)
        mujoco.mj_resetDataKeyframe(model, data, key)
        data.qvel.fill(0)
        data.qpos[qpos_ids] = q
        data.qpos[ball_qpos] = row[16:]
        data.ctrl[control_ids] = q
        mujoco.mj_forward(model, data)
        initial_contacts = hand_contacts()
        penetration = np.any(data.contact.dist[initial_contacts] < -.003)
        max_joint_error = 0.0
        for _ in range(3):
            mujoco.mj_step(model, data, nstep=setup["physics_steps_per_control"])
            pos = data.qpos[ball_start:ball_start + 3]
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                reason = "nonfinite"
                break
            max_joint_error = max(max_joint_error, np.max(np.abs(data.qpos[qpos_ids] - q)))
            if pos[2] < z_threshold:
                reason = "fell_below_drop_height"
                break
            if np.linalg.norm(pos - row[16:19]) > .02:
                reason = "ball_displacement_gt_2cm"
                break
        if reason is None:
            reason = "passed" if len(hand_contacts()) else "no_final_hand_contact"
            if reason == "passed":
                kept.append(np.concatenate((q, row[16:])))
        outcomes.append({"reason": reason, "initial_contact": bool(len(initial_contacts)),
                         "initial_penetration_gt_3mm": bool(penetration),
                         "joint_error_gt_0p1rad": bool(max_joint_error > .1)})
    return np.asarray(kept, dtype=np.float32).reshape(-1, 23), outcomes


def replay_summary(outcomes):
    reasons = Counter(row["reason"] for row in outcomes)
    replayed = [row for row in outcomes if "initial_contact" in row]
    failed = [row for row in replayed if row["reason"] != "passed"]
    return {"candidates": len(outcomes), "passed": reasons["passed"], "reasons": dict(reasons),
            "replayed_failed": len(failed),
            "failed_without_initial_contact": sum(not row["initial_contact"] for row in failed),
            "failed_with_initial_penetration_gt_3mm":
                sum(row["initial_penetration_gt_3mm"] for row in failed),
            "failed_with_joint_error_gt_0p1rad":
                sum(row["joint_error_gt_0p1rad"] for row in failed)}


def prepare(takes, config, output, seed):
    if output.exists():
        raise FileExistsError(output)
    cfg, setup = contract("so3_absolute/ball", config)
    origin = torch.tensor(setup["palm_origin_world_m"], dtype=torch.float32)
    frame = torch.tensor(setup["world_from_palm"], dtype=torch.float32)
    palm_quat = torch.tensor(setup["world_from_palm_wxyz"], dtype=torch.float32)
    limits = torch.tensor(setup["joint_limits_rad"], dtype=torch.float32)
    mid = limits.mean(dim=1)
    radius = (limits[:, 1] - limits[:, 0]) / 2
    pairs, candidates, sources = [], [], []
    for take in takes:
        samples = 0
        candidate_count = 0
        for values, rot in control_segments(take, setup["control_dt_s"]):
            q, pos = torch.as_tensor(values, dtype=torch.float32).split((16, 3), dim=1)
            quat = torch.as_tensor(rot, dtype=torch.float32)
            features = motion_features((q - mid) / (radius + 1e-8), pos, quat)
            pairs.append(torch.cat((features[:-1], features[1:]), dim=1))
            samples += len(features) - 1
            # Reduce near-duplicates before replaying every fifth control frame.
            selection = slice(None, None, 5)
            candidate_count += len(q[selection])
            candidates.append(torch.cat((q[selection], pos[selection] @ frame.T + origin,
                                         quat_mul(palm_quat, quat[selection])), dim=1).numpy())
        sources.append({"name": take.name, "sha256": sha256(take), "pairs": samples,
                        "candidate_count": candidate_count})
    if not pairs:
        raise ValueError("No contiguous demonstration pairs at the training control rate")
    candidates = np.concatenate(candidates)
    verified, outcomes = replay_filter(candidates, cfg.env.scene.model_file, setup,
                                       float(cfg.env.terminations.object_dropped.params.z_threshold))
    start = 0
    for source in sources:
        end = start + source.pop("candidate_count")
        source["replay"] = replay_summary(outcomes[start:end])
        start = end
    official_path = cfg.env.events.reset_from_grasp_cache.params.cache_path
    official = load_grasp_cache(official_path)
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "verified_states.npy", verified)
    artifacts = ["verified_states.npy", "motion_pairs.pt"]
    cache_rows = 0
    if len(verified):
        cache = mixed_grasp_cache(official, verified, seed)
        np.save(output / "reset_cache.npy", cache)
        artifacts.append("reset_cache.npy")
        cache_rows = len(cache)
    pairs = torch.cat(pairs)
    atomic_save({"format": "hw2_motion_pairs_v1", "pairs": pairs,
                 "palm_origin": origin, "world_from_palm": frame, "palm_quat": palm_quat},
                output / "motion_pairs.pt")
    metadata = {
        "task": "so3_absolute/ball", "control_dt_s": setup["control_dt_s"],
        "replay_dt_s": setup["sim_dt_s"], "replay_controls": 3,
        "config_sha256": sha256(config), "official_cache_sha256": sha256(official_path),
        "motion_pairs": len(pairs), "replay_candidates": len(candidates),
        "replay": replay_summary(outcomes),
        "verified_states": len(verified), "cache_rows": cache_rows,
        "demo_fraction": .25 if cache_rows else 0.0,
        "sampling_seed": seed, "takes": sources,
        "artifacts": {name: sha256(output / name) for name in artifacts},
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {k: v for k, v in metadata.items() if k != "takes"}


def passed_pair_mask(outcomes):
    accepted = torch.tensor([item["reason"] == "passed" for item in outcomes], dtype=torch.bool)
    return accepted[:-1] & accepted[1:]


def prepare_relative(takes, config, output, source_manifest=None):
    """Make H2b transitions with both 20 Hz endpoints passing CPU replay."""
    if output.exists():
        raise FileExistsError(output)
    cfg, setup = contract("so3_absolute/ball", config)
    origin = torch.tensor(setup["palm_origin_world_m"], dtype=torch.float32)
    frame = torch.tensor(setup["world_from_palm"], dtype=torch.float32)
    palm_quat = torch.tensor(setup["world_from_palm_wxyz"], dtype=torch.float32)
    limits = torch.tensor(setup["joint_limits_rad"], dtype=torch.float32)
    mid = limits.mean(dim=1)
    radius = (limits[:, 1] - limits[:, 0]) / 2
    segments, candidates = [], []
    for take in takes:
        for values, rot in control_segments(take, setup["control_dt_s"]):
            q, pos = torch.as_tensor(values, dtype=torch.float32).split((16, 3), dim=1)
            quat = torch.as_tensor(rot, dtype=torch.float32)
            segments.append((take, ((q - mid) / (radius + 1e-8), pos, quat)))
            candidates.append(torch.cat((q, pos @ frame.T + origin, quat_mul(palm_quat, quat)), dim=1).numpy())
    if not candidates:
        raise ValueError("No contiguous demonstration pairs at the training control rate")
    _, outcomes = replay_filter(np.concatenate(candidates), cfg.env.scene.model_file, setup,
                                float(cfg.env.terminations.object_dropped.params.z_threshold))
    start = 0
    pairs = []
    counts = Counter()
    for take, state in segments:
        end = start + len(state[0])
        mask = passed_pair_mask(outcomes[start:end])
        previous = tuple(value[:-1][mask] for value in state)
        following = tuple(value[1:][mask] for value in state)
        pairs.append(relative_motion_pair(previous, following))
        counts[take] += int(mask.sum())
        start = end
    pairs = torch.cat(pairs).reshape(-1, RELATIVE_PAIR_WIDTH)
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "motion_relative_pairs.pt"
    if len(pairs):
        atomic_save({"format": RELATIVE_FORMAT, "pairs": pairs, "palm_origin": origin,
                     "world_from_palm": frame, "palm_quat": palm_quat}, dataset)
    metadata = {
        "format": RELATIVE_FORMAT, "task": "so3_absolute/ball",
        "control_dt_s": setup["control_dt_s"], "replay_dt_s": setup["sim_dt_s"],
        "replay_controls": 3, "pair_gate": "both consecutive endpoints pass",
        "config_sha256": sha256(config), "motion_pairs": len(pairs),
        "source_manifest_sha256": sha256(source_manifest) if source_manifest else None,
        "replay": replay_summary(outcomes),
        "dataset_sha256": sha256(dataset) if len(pairs) else None,
        "takes": [{"name": p.name, "sha256": sha256(p), "pairs": counts[p]} for p in takes],
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {key: value for key, value in metadata.items() if key != "takes"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--takes-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=1, type=int)
    parser.add_argument("--motion-relative", action="store_true",
                        help="Prepare H2b transitions from a complete v3 export")
    args = parser.parse_args()
    takes = sorted(args.takes_dir.glob("*.npz"))
    if not takes:
        parser.error("Expected a directory of NPZ takes")
    if args.motion_relative:
        manifest_path = args.takes_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        declared = sorted(f"{take['take_id']}.npz" for take in manifest["takes"])
        if manifest["version"] != "retarget_v3" or declared != [p.name for p in takes]:
            parser.error("Relative motion requires a complete retarget_v3 export and manifest")
        summary = prepare_relative(takes, args.config, args.output, source_manifest=manifest_path)
    else:
        summary = prepare(takes, args.config, args.output, args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

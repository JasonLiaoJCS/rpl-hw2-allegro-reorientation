"""Fit a causal target correction from simulated video-style kinematics."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from hw2_dexhand.student.distill import atomic_save, episode_split, sha256
from hw2_dexhand.student.video_demonstrations import contract, read_take


TIP_GEOMS = ("ff_tip_col", "mf_tip_col", "rf_tip_col", "th_tip_col")
RIDGE = .01


def fingertip_gaps(model, q, ball_world, ball_radius):
    """Signed ball-to-capsule surface gap in metres from retargeted pose."""
    data = mujoco.MjData(model)
    ids = [model.geom(name).id for name in TIP_GEOMS]
    radius, half_length = model.geom_size[ids, :2].T
    gaps = np.empty((len(q), len(ids)))
    for t, joints in enumerate(q):
        data.qpos[:16] = joints
        mujoco.mj_kinematics(model, data)
        offset = ball_world[t] - data.geom_xpos[ids]
        axis = data.geom_xmat[ids].reshape(4, 3, 3)[:, :, 2]
        along = np.clip((offset * axis).sum(axis=1), -half_length, half_length)
        gaps[t] = np.linalg.norm(offset - along[:, None] * axis, axis=1) - radius - ball_radius
    return gaps


def causal_difference(values, dt):
    return np.diff(values, axis=0, prepend=values[:1]) / dt


def apply_targets(desired, initial, lower, upper, scale):
    result = np.empty_like(desired)
    result[0] = initial
    for t in range(1, len(result)):
        previous = result[t - 1]
        result[t] = (previous + (desired[t] - previous).clip(-scale, scale)).clip(lower, upper)
    return result


def target_history(targets, indices):
    history = indices[:, None] + np.arange(-2, 1)
    return targets[history].reshape(-1, 48)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--target-only", type=Path, required=True)
    parser.add_argument("--takes", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    native = torch.load(args.native, map_location="cpu", weights_only=True)
    target_only = torch.load(args.target_only, map_location="cpu", weights_only=True)
    metadata = native["metadata"]
    if (metadata["student_config_sha256"] != sha256(args.config)
            or metadata["goal_mode"] != "original_task"
            or target_only["metadata"]["native_dataset_sha256"] != sha256(args.native)
            or target_only["metadata"]["substituted_groups"] != ["target"]
            or not torch.equal(native["actions"], target_only["actions"])
            or not torch.equal(native["episode_ids"], target_only["episode_ids"])):
        raise ValueError("Expected matched native and reconstructed-target datasets")

    cfg, setup = contract(metadata["cell"], args.config)
    model = mujoco.MjModel.from_xml_path(str(cfg.env.scene.model_file))
    ids = [model.joint(name).id for name in setup["joint_names"]]
    if not np.array_equal(model.jnt_qposadr[ids], np.arange(16)):
        raise ValueError("Unexpected Allegro joint ordering")
    if any(model.geom(name).type[0] != mujoco.mjtGeom.mjGEOM_CAPSULE for name in TIP_GEOMS):
        raise ValueError("Expected four capsule fingertip collision geoms")

    lower, upper = np.array(setup["joint_limits_rad"]).T
    dt, scale = setup["control_dt_s"], setup["action_scale_rad"]
    sources = {row["name"]: row for row in metadata["takes"]}
    takes = []
    for take_id, path in enumerate(sorted(args.takes.glob("expert_*.npz"))):
        if path.name not in sources:
            continue
        row = sources[path.name]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Source take changed: {path}")
        t, q, pos, _, valid = read_take(path)
        count = row["valid_steps"]
        if (int(valid.sum()) != count or not valid[:count].all()
                or not np.allclose(t, t[0] + dt * np.arange(len(t)), atol=1e-8, rtol=0)):
            raise ValueError(f"Expected one contiguous simulator take: {path}")
        q, pos = q[:count], pos[:count]
        world = pos @ np.array(setup["world_from_palm"]).T + setup["palm_origin_world_m"]
        gaps = fingertip_gaps(model, q, world, setup["ball_radius_m"])
        velocity = causal_difference(q, dt)
        proximity = np.repeat(np.exp(-np.maximum(gaps, 0) / .015), 4, axis=1)
        features = np.column_stack((q, velocity, gaps, causal_difference(gaps, dt),
                                    proximity, proximity * q, proximity * velocity))
        base = apply_targets(q, q[0].clip(lower, upper), lower, upper, scale)
        selected = np.arange(2, count - metadata["hindsight_steps"])
        takes.append((take_id, features, base, selected))

    ids = np.concatenate([np.full(len(s), take_id) for take_id, _, _, s in takes])
    np.testing.assert_array_equal(ids, native["episode_ids"].numpy())
    baseline = np.concatenate([target_history(base, s) for _, _, base, s in takes])
    np.testing.assert_allclose(baseline, target_only["observations"][:, 48:96], atol=1e-6, rtol=0)
    features = np.concatenate([x[s] for _, x, _, s in takes])
    truth = native["observations"][:, 80:96].numpy()
    residual = truth - baseline[:, 32:]
    train, valid = (x.numpy() for x in episode_split(native["episode_ids"], 1))
    center = features[train].mean(axis=0)
    spread = features[train].std(axis=0).clip(1e-8)
    design = (features[train] - center) / spread
    intercept = residual[train].mean(axis=0)
    count = len(train)
    coefficient = np.linalg.solve(design.T @ design / count + RIDGE * np.eye(design.shape[1]),
                                  design.T @ (residual[train] - intercept) / count)

    history = []
    for _, x, base, selected in takes:
        desired = base + intercept + (x - center) / spread @ coefficient
        corrected = apply_targets(desired, base[0], lower, upper, scale)
        history.append(target_history(corrected, selected))
    history = np.concatenate(history)
    if not np.isfinite(history).all():
        raise ValueError("Corrected joint targets are non-finite")
    stats = {"train_rows": len(train), "held_out_rows": len(valid),
             "train_takes": len(np.unique(ids[train])), "held_out_takes": len(np.unique(ids[valid])),
             "ridge": RIDGE}
    for label, prediction in (("baseline", baseline), ("corrected", history)):
        error = np.abs(prediction[valid, 32:] - truth[valid])
        stats[label] = {"target_mae_rad": float(error.mean()), "per_joint_mae_rad": error.mean(0).tolist()}

    args.out.mkdir(parents=True, exist_ok=False)
    obs = native["observations"].clone()
    obs[:, 48:96] = torch.as_tensor(history, dtype=obs.dtype)
    atomic_save(native | {"observations": obs, "metadata": metadata | {
        "source": "simulated_target_residual_control", "substituted_groups": ["target"], "residual": stats,
    }}, args.out / "corrected.pt")
    np.savez(args.out / "ridge_model.npz", center=center, spread=spread, intercept=intercept, coefficient=coefficient)
    (args.out / "diagnostic.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

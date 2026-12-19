"""Convert retargeted Allegro video takes into a P1 behavior-cloning dataset."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from hw2_dexhand.eval.config import compose_student, create_env
from hw2_dexhand.eval.policy import load_policy
from hw2_dexhand.eval.tasks import parse_cell
from hw2_dexhand.student.distill import atomic_save, sha256
from hw2_dexhand.tasks.allegro_inhand.quaternion import (
    quat_canonicalize, quat_error_magnitude, quat_inv, quat_mul, yaw_to_quat,
)


CELLS = ("so3_absolute/ball", "yaw_absolute/ball")
TERMS = {
    "joint_pos": "hand_joint_pos_normalized",
    "joint_target": "joint_position_target",
    "object_pos": "object_pos_w",
    "goal_rel_quat": "goal_relative_quat",
}
VELOCITY_TERMS = {"object_lin_vel": "object_lin_vel_w", "object_ang_vel": "object_ang_vel_w"}


def contract(cell, overlay):
    cfg = compose_student(parse_cell(cell), overlay)
    terms = cfg.env.observations.policy.terms
    group = cfg.env.observations.policy
    velocity = list(terms) == [*TERMS, *VELOCITY_TERMS]
    expected = TERMS | VELOCITY_TERMS if velocity else TERMS
    if (list(cfg.algo.obs_groups.actor) != ["policy"] or not group.concatenate_terms
            or list(terms) != list(expected)
            or any(str(terms[k].func).rsplit(".", 1)[-1] != v for k, v in expected.items())
            or [int(terms[k].history_length) for k in expected] != [3, 3, 3, 0] + ([0, 0] if velocity else [])
            or bool(group.get("enable_corruption", False))):
        raise ValueError("Expected the 109-column P1 layout, optionally followed by six world velocity values")
    action = cfg.env.actions.hand
    if (list(cfg.env.actions) != ["hand"] or list(action.actuator_names) != [".*"]
            or not str(action._target_).endswith(".IntegratedJointPositionActionCfg")):
        raise ValueError("Expected one integrated position action across the Allegro hand")
    timing = (float(cfg.env.ctrl_dt), float(cfg.env.sim_dt), float(action.scale))
    if not all(math.isfinite(value) and value > 0 for value in timing):
        raise ValueError("The control time step, physics time step and action scale must be positive")
    model = mujoco.MjModel.from_xml_path(str(cfg.env.scene.model_file))
    names = list(cfg.env.scene.entities.robot.joint_names)
    actuator_names = list(cfg.env.scene.entities.robot.actuator_names)
    ids = np.array([model.joint(name).id for name in names])
    actuator_ids = np.array([model.actuator(name).id for name in actuator_names])
    if (len(names) != 16 or model.njnt != 17 or len(actuator_names) != 16
            or not np.array_equal(model.actuator_trnid[actuator_ids, 0], ids)):
        raise ValueError("Allegro joint and actuator order do not agree")
    palm = model.body("palm")
    if palm.parentid[0] != 0 or palm.jntnum[0] != 0:
        raise ValueError("Expected a fixed palm directly in the world frame")
    model_data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, model_data, model.key("home").id)
    mujoco.mj_forward(model, model_data)
    matrix = model_data.xmat[palm.id].reshape(3, 3).copy()
    origin = model_data.xpos[palm.id].copy()
    pose = model_data.xquat[palm.id].copy()
    ball = model_data.body("object").xpos.copy()
    limits = model.jnt_range[ids].copy()
    # Use the very same limits the action term and observation term see.
    env = create_env(cfg, num_envs=1, root_dir=Path.cwd())
    try:
        runtime_names = list(env.scene["robot"].joint_names)
        soft = env.scene["robot"].data.soft_joint_pos_limits("cpu").reshape(-1, 16, 2)[0].numpy().copy()
        if runtime_names != names or not np.allclose(soft, limits, atol=1e-6, rtol=0):
            raise ValueError("Live environment has a different joint order or soft limits")
    finally:
        env.close()
    return cfg, {
        "cell": cell, "control_dt_s": timing[0], "sim_dt_s": timing[1],
        "physics_steps_per_control": round(timing[0] / timing[1]),
        "success_tolerance_rad": float(cfg.env.commands.goal.success_tolerance_rad),
        "yaw_range": list(cfg.env.commands.goal.yaw_range),
        "observation_width": 115 if velocity else 109,
        "action_scale_rad": timing[2], "joint_names": names, "joint_limits_rad": soft.tolist(),
        "ball_radius_m": float(model.geom("object").size[0]),
        "palm_origin_world_m": origin.tolist(), "world_from_palm": matrix.tolist(),
        "world_from_palm_wxyz": pose.tolist(), "home_ball_world_m": ball.tolist(),
        "home_ball_palm_m": ((ball - origin) @ matrix).tolist(),
    }


def read_take(path):
    with np.load(path, allow_pickle=False) as data:
        t, q, pos, rot, valid = (data[key] for key in ("t", "q", "ball_pos", "ball_quat", "valid"))
    if (t.ndim != 1 or len(t) < 2 or q.shape != (len(t), 16)
            or pos.shape != (len(t), 3) or rot.shape != (len(t), 4)
            or valid.shape != t.shape or valid.dtype.kind != "b"
            or not np.isfinite(t).all() or not (np.diff(t) > 0).all()):
        raise ValueError(f"{path}: invalid take shapes, validity mask or timestamps")
    norms = np.linalg.norm(rot[valid], axis=1)
    if (not all(np.isfinite(x[valid]).all() for x in (q, pos, rot))
            or np.any(np.abs(norms - 1) > .02)):
        raise ValueError(f"{path}: valid rows need finite values and unit wxyz quaternions")
    return t.astype(float), q.astype(float), pos.astype(float), rot.astype(float), valid


def resample(t, values, rotation, grid):
    upper = np.searchsorted(t, grid, side="right").clip(1, len(t) - 1)
    lower = upper - 1
    fraction = ((grid - t[lower]) / (t[upper] - t[lower])).clip(0, 1)[:, None]
    linear = values[lower] + fraction * (values[upper] - values[lower])
    rotation = rotation / np.linalg.norm(rotation, axis=1, keepdims=True)
    a, b = rotation[lower], rotation[upper]
    dot = (a * b).sum(axis=1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    theta = np.arccos(np.abs(dot).clip(0, 1))
    # sinc form is continuous as theta goes to zero and handles equal quaternions.
    den = np.sinc(theta / np.pi)
    wa = (1 - fraction) * np.sinc((1 - fraction) * theta / np.pi) / den
    wb = fraction * np.sinc(fraction * theta / np.pi) / den
    return linear, wa * a + wb * b


def project_yaw(quaternion):
    w, x, y, z = quaternion.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


def held_goals(current, setup, rng):
    """Use attained endpoints as piecewise-constant hindsight goals."""
    yaw = setup["cell"].startswith("yaw_")
    angle = project_yaw(current) if yaw else None
    trajectory = yaw_to_quat(angle) if yaw else current
    travel = np.r_[0., quat_error_magnitude(trajectory[1:], trajectory[:-1]).cumsum(0).numpy()]
    tolerance = setup["success_tolerance_rad"]
    goals = torch.empty_like(trajectory)
    start = 0
    while start < len(trajectory) - 1:
        # Draw goal distances using the same absolute target distribution as the task.
        if yaw:
            diff = rng.uniform(*setup["yaw_range"], size=128) - float(angle[start])
            distances = np.abs(np.arctan2(np.sin(diff), np.cos(diff)))
        else:
            candidates = torch.as_tensor(rng.normal(size=(128, 4)), dtype=current.dtype)
            distances = quat_error_magnitude(candidates, trajectory[start]).numpy()
        eligible = distances[distances > tolerance]
        if not len(eligible):
            raise ValueError("Could not draw a goal distance above the success tolerance")
        end = min(int(np.searchsorted(travel, travel[start] + eligible[0])), len(trajectory) - 1)
        while end < len(trajectory) - 1 and float(quat_error_magnitude(trajectory[end], trajectory[start])) <= tolerance:
            end += 1
        goals[start:end] = trajectory[end]
        start = end
    goals[-1] = trajectory[-1]
    return goals


def segment_examples(t, q, pos, rot, setup, horizon, *, goal_mode="sliding", rng=None):
    dt, scale = setup["control_dt_s"], setup["action_scale_rad"]
    grid = t[0] + np.arange(math.floor((t[-1] - t[0]) / dt + 1e-8) + 1) * dt
    trim = horizon if goal_mode == "sliding" else 1
    if len(grid) < trim + 3:
        return None
    values, rot = resample(t, np.column_stack((q, pos)), rot, grid)
    q, pos = values[:, :16], values[:, 16:]
    pos = pos @ np.array(setup["world_from_palm"]).T + setup["palm_origin_world_m"]
    quat = torch.from_numpy(rot)
    world = torch.tensor(setup["world_from_palm_wxyz"], dtype=quat.dtype).expand_as(quat)
    current = quat_mul(world, quat)
    if goal_mode == "held":
        goal = held_goals(current, setup, rng)[:-1]
    else:
        goal = current[horizon:]
        if setup["cell"].startswith("yaw_"):
            goal = yaw_to_quat(project_yaw(goal))
    relative = quat_canonicalize(quat_mul(goal, quat_inv(current[:-trim]))).numpy()
    lower, upper = np.array(setup["joint_limits_rad"]).T
    normalized = (q - (lower + upper) / 2) / ((upper - lower) / 2 + 1e-8)
    targets, actions = np.empty_like(q), np.empty_like(q[:-1])
    targets[0] = q[0].clip(lower, upper)
    for i in range(len(actions)):
        actions[i] = ((q[i + 1] - targets[i]) / scale).clip(-1, 1)
        targets[i + 1] = (targets[i] + scale * actions[i]).clip(lower, upper)
    indexes = np.arange(2, len(q) - trim)
    history = indexes[:, None] + np.arange(-2, 1)
    obs = np.column_stack((normalized[history].reshape(-1, 48), targets[history].reshape(-1, 48),
                           pos[history].reshape(-1, 9), relative[indexes]))
    if setup["observation_width"] == 115:
        linear = (pos[indexes] - pos[indexes - 1]) / dt
        delta = quat_canonicalize(quat_mul(current[indexes], quat_inv(current[indexes - 1])))
        axis = delta[:, 1:]
        sine = torch.linalg.vector_norm(axis, dim=1, keepdim=True)
        angle = 2 * torch.atan2(sine, delta[:, :1])
        angular = (axis * angle / sine.clamp_min(1e-12) / dt).numpy()
        obs = np.column_stack((obs, linear, angular))
    return obs, actions[indexes]


def convert(takes, overlay, setup, output, *, hindsight_seconds, max_gap_seconds,
            goal_mode="sliding", goal_seed=0):
    if (not math.isfinite(hindsight_seconds) or hindsight_seconds < setup["control_dt_s"]
            or not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0):
        raise ValueError("Expected a positive gap limit and hindsight of at least one control step")
    horizon = round(hindsight_seconds / setup["control_dt_s"])
    rng = np.random.default_rng(goal_seed)
    obs, actions, episodes, sources = [], [], [], []
    for take_id, path in enumerate(takes):
        t, q, pos, rot, valid = read_take(path)
        breaks = np.flatnonzero((np.diff(t) > max_gap_seconds) | ~valid[:-1] | ~valid[1:]) + 1
        sample_count = 0
        for ids in np.split(np.arange(len(t)), breaks):
            if not valid[ids[0]]:
                continue
            result = segment_examples(t[ids], q[ids], pos[ids], rot[ids], setup, horizon,
                                      goal_mode=goal_mode, rng=rng)
            if result is None:
                continue
            x, y = result
            obs.append(x)
            actions.append(y)
            # Keep one video take in one BC split even when tracking gaps divide it.
            episodes.append(np.full(len(x), take_id, dtype=np.int64))
            sample_count += len(x)
        sources.append({"sha256": sha256(path), "video_rows": len(t), "samples": sample_count})
    if not obs:
        raise ValueError("No contiguous valid segment covers the history and hindsight horizon")
    x = torch.as_tensor(np.concatenate(obs), dtype=torch.float32)
    y = torch.as_tensor(np.concatenate(actions), dtype=torch.float32)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Video conversion produced non-finite samples")
    metadata = {
        **setup, "source": "retargeted_allegro_video_v1", "student_config_sha256": sha256(overlay),
        "samples": len(x), "takes_with_samples": len(set(np.concatenate(episodes))),
        "goal_mode": goal_mode, "goal_seed": goal_seed if goal_mode == "held" else None,
        "hindsight_steps": horizon if goal_mode == "sliding" else None, "max_gap_seconds": max_gap_seconds,
        "saturated_action_fraction": float((y.abs() >= 1).float().mean()), "takes": sources,
    }
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_save({"observations": x, "actions": y, "episode_ids": torch.from_numpy(np.concatenate(episodes)),
                 "metadata": metadata}, output)
    return metadata


def capture_expert(cfg, setup, checkpoint, directory, seed, num_envs=4, steps=80):
    """Write short simulated takes in the same interchange format as the video tracker."""
    directory.mkdir(parents=True, exist_ok=False)
    env = create_env(cfg, num_envs=num_envs, root_dir=Path.cwd())
    try:
        env.seed(seed)
        env.init_state()
        loaded = load_policy(cfg, env, checkpoint, device="cpu")
        wrapped = loaded.wrapped_env
        wrapped.episode_length_buf = torch.zeros(num_envs, dtype=torch.int64)
        obs = wrapped.get_observations()
        goal_term = env.command_manager.get_term("goal")
        lower, upper = np.array(setup["joint_limits_rad"]).T
        rotation = np.array(setup["world_from_palm"])
        inverse = quat_inv(torch.tensor(setup["world_from_palm_wxyz"], dtype=torch.float32)).expand(num_envs, -1)
        sensors = env.scene.bind_sensor_data(("ff_contact", "mf_contact", "rf_contact", "th_contact"))
        action_term = env.action_manager.get_term("hand")
        arrays = []
        valid = np.ones(num_envs, dtype=bool)
        with torch.inference_mode():
            for _ in range(steps):
                features = obs["actor"]
                if features.shape != (num_envs, setup["observation_width"]):
                    raise ValueError("Unexpected observation shape during expert capture")
                q = features[:, 32:48].numpy() * ((upper - lower) / 2 + 1e-8) + (lower + upper) / 2
                pos = (features[:, 102:105].numpy() - setup["palm_origin_world_m"]) @ rotation
                ball_quat = goal_term.current_quat()
                if ball_quat is None:
                    raise RuntimeError("Ball orientation is unavailable after reset")
                relative = quat_canonicalize(quat_mul(goal_term.command, quat_inv(ball_quat)))
                torch.testing.assert_close(relative, features[:, 105:109], atol=1e-6, rtol=0)
                rot = quat_mul(inverse, ball_quat).numpy().copy()
                action = loaded.policy(obs)
                reading = sensors.read()
                if isinstance(reading, dict):
                    reading = np.column_stack([np.asarray(reading[name]).reshape(num_envs)
                                               for name in sensors.names])
                contact = np.asarray(reading).reshape(num_envs, 4) > 0
                arrays.append((q.copy(), pos.copy(), rot, valid.copy(), action.cpu().numpy().copy(),
                               action_term.target.cpu().numpy().copy(), contact, features.cpu().numpy().copy()))
                obs, _, done, _ = wrapped.step(action)
                valid &= ~done.cpu().numpy().astype(bool).ravel()
        q, pos, rot, valid, actions, targets, contact, native_obs = map(np.stack, zip(*arrays))
        t = np.arange(len(q)) * setup["control_dt_s"]
        for i in range(q.shape[1]):
            np.savez_compressed(directory / f"expert_{i}.npz", t=t, q=q[:, i], ball_pos=pos[:, i],
                                ball_quat=rot[:, i], valid=valid[:, i], expert_action=actions[:, i],
                                expert_target=targets[:, i], fingertip_contact=contact[:, i],
                                expert_observation=native_obs[:, i])
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=CELLS, default=CELLS[0])
    parser.add_argument("--config", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("contract")
    data = commands.add_parser("convert")
    data.add_argument("takes", type=Path, nargs="+")
    data.add_argument("--output", type=Path, required=True)
    data.add_argument("--hindsight-seconds", type=float, default=1.0)
    data.add_argument("--max-gap-seconds", type=float, default=.1)
    data.add_argument("--goal-mode", choices=("sliding", "held"), default="sliding")
    data.add_argument("--goal-seed", type=int, default=0)
    expert = commands.add_parser("capture-expert")
    expert.add_argument("--checkpoint", required=True, type=Path)
    expert.add_argument("--output-dir", required=True, type=Path)
    expert.add_argument("--seed", type=int, default=100)
    expert.add_argument("--envs", type=int, default=4)
    expert.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()
    cfg, setup = contract(args.cell, args.config)
    if args.command == "capture-expert":
        if args.envs < 1 or args.steps < 2:
            parser.error("capture-expert requires at least one environment and two steps")
        capture_expert(cfg, setup, args.checkpoint, args.output_dir, args.seed, args.envs, args.steps)
    elif args.command == "convert":
        setup = convert(args.takes, args.config, setup, args.output, hindsight_seconds=args.hindsight_seconds,
                        max_gap_seconds=args.max_gap_seconds, goal_mode=args.goal_mode, goal_seed=args.goal_seed)
    print(json.dumps(setup, indent=2))


if __name__ == "__main__":
    main()

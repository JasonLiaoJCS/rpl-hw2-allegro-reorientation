"""Evaluation-only P3 comparison at six preregistered training-range conditions."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from hw2_dexhand.eval.challenges import Challenge
from hw2_dexhand.eval.config import compose_evaluation, compose_student, create_env
from hw2_dexhand.eval.policy import load_policy, resolve_checkpoint
from hw2_dexhand.eval.rollout import run_evaluation_episodes
from hw2_dexhand.eval.tasks import parse_cell

CELL = "adapt/yaw_absolute/ball"
NOMINAL = (1., 1., 0., 0., 0., 1.)
CONDITIONS = {
    "heavy": (1.5, 1., 1.),
    "light": (.5, 1., 1.),
    "slippery": (1., .6, 1.),
    "weak": (1., 1., .7),
    "heavy_slippery": (1.5, .6, 1.),
    "heavy_weak": (1.5, 1., .7),
}


def replace_teacher_physics(observations, values):
    """Replace raw teacher inputs without mutating the environment observations."""
    replacement = observations.clone(recurse=False)
    critic = observations["critic"].clone()
    critic[..., -len(values):] = critic.new_tensor(values)
    replacement.set("critic", critic)
    return replacement


def diagnostic_challenge(name, training):
    mass, friction, gain = CONDITIONS[name]
    obj = training.env.events.randomize_object_physics.params
    hand = training.env.events.randomize_hand_gains.params
    values_and_ranges = ((mass, obj.mass_scale_range), (friction, obj.friction_scale_range),
                         (0., obj.com_offset_range), (gain, hand.kp_scale_range))
    if not all(bounds[0] <= value <= bounds[1] for value, bounds in values_and_ranges):
        raise ValueError("Diagnostic conditions must remain within the official training range")
    return Challenge(name, config={"env": {"events": {
        "randomize_object_physics": {"params": {"mass_scale_range": [mass, mass],
                                                  "friction_scale_range": [friction, friction],
                                                  "com_offset_range": [0., 0.]}},
        "randomize_hand_gains": {"params": {"kp_scale_range": [gain, gain]}},
    }}})


def run_condition(args):
    spec = parse_cell(CELL)
    training = compose_student(spec, args.teacher_config)
    challenge = diagnostic_challenge(args.condition, training)
    mass, friction, gain = CONDITIONS[args.condition]
    physical_values = (mass, friction, 0., 0., 0., gain)
    arms = {
        "teacher_true": (args.teacher, args.teacher_config, True, False),
        "teacher_nominal": (args.teacher, args.teacher_config, True, True),
        "student_v2": (args.student, args.student_config, False, False),
    }
    outputs = {}
    for name, (checkpoint, config, privileged, nominal) in arms.items():
        path = resolve_checkpoint(checkpoint)
        cfg, _ = compose_evaluation(spec, config, allow_privileged=privileged)
        cfg = challenge.apply(cfg)
        env = create_env(cfg, num_envs=16, root_dir=".")
        try:
            loaded = load_policy(cfg, env, path, device="cpu")
            observed = None

            def actor(obs):
                nonlocal observed
                if privileged and observed is None:
                    raw = obs["critic"][..., -6:]
                    torch.testing.assert_close(raw, raw.new_tensor(physical_values).expand_as(raw))
                    observed = raw[0].tolist()
                return loaded.policy(replace_teacher_physics(obs, NOMINAL) if nominal else obs)

            with torch.inference_mode():
                metrics = run_evaluation_episodes(env, loaded.wrapped_env, actor, rounds=4, seed=0).to_dict()
            assert metrics["summary"]["num_episodes"] == 64
        finally:
            env.close()
        outputs[name] = {"metrics": metrics, "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "config_sha256": hashlib.sha256(Path(config).read_bytes()).hexdigest(),
                         "observed_physics": observed}
        print(name, metrics["summary"]["goals_per_episode"], flush=True)
    result = {"cell": CELL, "condition": args.condition, "base_seed": 0, "cpu": True,
              "physical_values": physical_values, "teacher_nominal_inputs": NOMINAL, "arms": outputs}
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--teacher-config", required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--student-config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    run_condition(args)


if __name__ == "__main__":
    main()

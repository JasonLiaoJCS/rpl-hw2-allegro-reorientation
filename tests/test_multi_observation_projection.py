"""Check the P1-to-multi observation projection on the same live simulator state."""
import json
import math
from pathlib import Path
import unittest

from omegaconf import OmegaConf
from tensordict import TensorDict
import torch

from hw2_dexhand.eval.config import compose_evaluation, create_env
from hw2_dexhand.eval.tasks import parse_cell
from hw2_dexhand.student.multi_dagger import project_observations
from unilab.rl import RslRlVecEnvAdapter

ROOT = Path(__file__).resolve().parents[1]
MULTI_SLICES = {"joint_pos": (0, 48), "joint_target": (48, 96),
                "object_pos": (96, 105), "goal_rel_quat": (105, 109)}
EXTRA_SLICES = {
    "ball": {"object_lin_vel": (109, 112), "object_ang_vel": (112, 115)},
    "cube": {"object_quat": (109, 113), "object_lin_vel": (113, 116), "object_ang_vel": (116, 119)},
    "cylinder": {"object_quat": (109, 113), "object_lin_vel": (113, 116), "object_ang_vel": (116, 119)},
}


def term_slices(manager, group):
    start = 0
    output = {}
    for name, shape in zip(manager.active_terms[group], manager.group_obs_term_dim[group], strict=True):
        stop = start + math.prod(shape)
        output[name] = (start, stop)
        start = stop
    return output


def check_projection(obj, version):
    single, _ = compose_evaluation(parse_cell(f"so3_absolute/{obj}"), ROOT / f"configs/selected/p1_{obj}_{version}.yaml")
    multi, _ = compose_evaluation(parse_cell(f"multi/so3_absolute/{obj}"), ROOT / "configs/selected/p2_v3.yaml")
    assert OmegaConf.to_container(single.env.actions, resolve=True) == OmegaConf.to_container(multi.env.actions, resolve=True)
    # Ask the actual UniLab observation manager for both official groups on the
    # same state and history. Separate environments can diverge under RNG.
    OmegaConf.update(single, "env.observations.multi_check",
                     OmegaConf.to_container(multi.env.observations.policy, resolve=True), force_add=True)
    env = create_env(single, num_envs=2, root_dir=ROOT)
    try:
        env.seed(273)
        env.init_state()
        wrapped = RslRlVecEnvAdapter(env, device="cpu")
        manager = env.observation_manager
        expert = term_slices(manager, "policy")
        student = term_slices(manager, "multi_check")
        assert list(student.items()) == list(MULTI_SLICES.items())
        assert list(expert.items()) == list((MULTI_SLICES | EXTRA_SLICES[obj]).items())
        for step in range(5):
            groups = manager.compute()
            reference = groups["multi_check"]
            assert reference.shape == (2, 109)
            full = TensorDict({"policy": groups["policy"], "critic": groups["policy"]}, batch_size=[2])
            projected = project_observations(full, obj)
            assert set(projected.keys()) == {"policy"}
            assert torch.equal(projected["policy"], reference), (obj, step)
            if step < 4:
                action = .25 * torch.sin(torch.arange(32, dtype=torch.float32).reshape(2, 16) + step)
                wrapped.step(action)
        return {"p1_slices": expert, "multi_slices": student, "slice": [0, 109], "states": 10}
    finally:
        env.close()


class MultiProjectionTests(unittest.TestCase):
    def test_projection_matches_official_multi_observation_for_same_state(self):
        for obj, version in (("ball", "v3"), ("cube", "v2"), ("cylinder", "v3")):
            with self.subTest(object=obj):
                check_projection(obj, version)


if __name__ == "__main__":
    print(json.dumps({obj: check_projection(obj, version) for obj, version in
                      (("ball", "v3"), ("cube", "v2"), ("cylinder", "v3"))}, indent=2))

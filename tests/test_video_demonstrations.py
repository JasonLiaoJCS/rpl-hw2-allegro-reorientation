"""Checks for timing, action feedback and pose semantics of video conversion."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from hw2_dexhand.student.video_demonstrations import convert, held_goals, project_yaw, segment_examples
from hw2_dexhand.tasks.allegro_inhand.quaternion import yaw_to_quat


SETUP = {
    "cell": "so3_absolute/ball", "control_dt_s": .05, "action_scale_rad": .04,
    "observation_width": 115, "joint_limits_rad": [[-1., 1.]] * 16,
    "world_from_palm": [[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]],
    "world_from_palm_wxyz": [.5, .5, -.5, .5], "palm_origin_world_m": [0., 0., 0.],
}


class VideoDemonstrationsTests(unittest.TestCase):
    def test_held_goals_preserve_terminal_pause(self):
        class FixedYawSampler:
            next_yaw = .6

            def uniform(self, low, high, size):
                self.bounds = (low, high)
                target = self.next_yaw
                self.next_yaw += .7
                return np.full(size, target)

        angles = torch.tensor([0., .2, .4, .7, .9, 1.1, 1.4, 1.4, 1.4], dtype=torch.float64)
        setup = SETUP | {"cell": "yaw_absolute/ball", "yaw_range": [-np.pi, np.pi],
                         "success_tolerance_rad": .4}
        sampler = FixedYawSampler()
        goal = project_yaw(held_goals(yaw_to_quat(angles), setup, sampler))
        np.testing.assert_allclose(goal, [.7, .7, .7, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4])
        self.assertEqual(sampler.bounds, (-np.pi, np.pi))

    def test_world_pose_causal_velocity_and_integrated_target(self):
        t = np.arange(22) / 60
        t[1::3] += .002
        q = np.broadcast_to((2. * t)[:, None], (len(t), 16))
        pos = np.column_stack((t, np.full(len(t), .01), np.full(len(t), .02)))
        yaw = np.column_stack((np.cos(t / 2), np.sin(t / 2), np.zeros((len(t), 2))))
        yaw[1::2] *= -1
        obs, actions = segment_examples(t, q, pos, yaw, SETUP, 2)
        self.assertEqual(obs.shape, (4, 115))
        np.testing.assert_allclose(obs[0, 32:48], .2, atol=1e-7)
        np.testing.assert_allclose(obs[0, 80:96], .08)
        np.testing.assert_allclose(obs[0, 102:105], [-.01, -.02, .10])
        np.testing.assert_allclose(obs[0, 105:109], [np.cos(.05), 0., 0., np.sin(.05)], atol=1e-7)
        np.testing.assert_allclose(obs[0, 109:115], [0., 0., 1., 0., 0., 1.], atol=1e-7)
        np.testing.assert_array_equal(actions, np.ones((4, 16)))

    def test_invalid_gap_keeps_take_in_one_split_and_resets_target(self):
        t = np.arange(13) * .05
        q = np.zeros((len(t), 16))
        q[7:] = .5
        valid = np.ones(len(t), dtype=bool)
        valid[6] = False
        q[6] = np.nan
        pos = np.zeros((len(t), 3))
        quat = np.tile([.5, -.5, .5, -.5], (len(t), 1))
        setup = SETUP | {"cell": "yaw_absolute/ball", "observation_width": 109}
        with tempfile.TemporaryDirectory() as root:
            source, overlay, output = (Path(root) / name for name in ("take.npz", "config.yaml", "demo.pt"))
            np.savez(source, t=t, q=q, ball_pos=pos, ball_quat=quat, valid=valid)
            overlay.write_text("{}", encoding="utf-8")
            convert([source], overlay, setup, output, hindsight_seconds=.05, max_gap_seconds=.1)
            data = torch.load(output, map_location="cpu", weights_only=True)
        np.testing.assert_array_equal(data["episode_ids"], np.zeros(6))
        np.testing.assert_array_equal(data["actions"], np.zeros((6, 16)))
        np.testing.assert_allclose(data["observations"][:, 80], [0., 0., 0., .5, .5, .5])
        np.testing.assert_array_equal(data["observations"][:, 105], np.ones(6))

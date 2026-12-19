import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from hw2_dexhand.student.motion_prior_ppo import (
    expert_gradient_penalty, motion_bonus, motion_features, p1_critic_features, relative_motion_pair,
)
from hw2_dexhand.student.state_demonstrations import (
    control_segments, mixed_grasp_cache, passed_pair_mask, replay_summary,
)
from hw2_dexhand.tasks.allegro_inhand.quaternion import quat_mul


class StateDemonstrationTests(unittest.TestCase):
    def test_relative_features_ignore_ball_reference_and_quaternion_sign(self):
        q = torch.linspace(-1., 1., 16).reshape(1, -1)
        position = torch.tensor([[.13, 0., .02]])
        zero = torch.tensor([[1., 0., 0., 0.]])
        turn = torch.tensor([[.6, 0., 0., .8]])
        basis = torch.tensor([[.5, -.5, .5, -.5]])
        prev = (q, position, zero)
        following = (q + .05, position + .01, turn)
        expected = relative_motion_pair(prev, following)
        self.assertEqual(expected.shape, (1, 41))
        torch.testing.assert_close(expected[:, 16:32], torch.full_like(q, .05))
        torch.testing.assert_close(expected[:, -3:], torch.tensor([[0., 0., 1.8545904]]))
        torch.testing.assert_close(relative_motion_pair(
            (q, position, -basis), (q + .05, position + .01, quat_mul(turn, basis))), expected)
        torch.testing.assert_close(relative_motion_pair(prev, prev)[:, -3:], torch.zeros(1, 3))
        pi = torch.tensor([[0., 0., -1., 0.]])
        torch.testing.assert_close(relative_motion_pair(prev, (q, position, pi)),
                                   relative_motion_pair(prev, (q, position, -pi)))

    def test_gradient_penalty_updates_discriminator_parameters(self):
        layer = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[2., -1.]]))
        features = torch.ones(4, 2, requires_grad=True)
        penalty = expert_gradient_penalty(layer(features), features)
        self.assertEqual(float(penalty.detach()), 5.0)
        penalty.backward()
        torch.testing.assert_close(layer.weight.grad, torch.tensor([[4., -2.]]))

    def test_relative_pairs_need_two_passing_endpoints(self):
        outcomes = [{"reason": name} for name in ("passed", "passed", "failed", "passed", "passed")]
        torch.testing.assert_close(passed_pair_mask(outcomes), torch.tensor([True, False, False, True]))
        self.assertEqual(passed_pair_mask([]).numel(), 0)

    def test_control_pairs_do_not_bridge_invalid_frames_or_tracking_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state_only.npz"
            t = np.array([0, .05, .10, .15, .20, .40, .45])
            q = np.repeat(np.arange(len(t))[:, None], 16, axis=1)
            np.savez(path, t=t, q=q, ball_pos=np.zeros((7, 3)),
                     ball_quat=np.tile([1., 0, 0, 0], (7, 1)),
                     valid=np.array([True, True, False, True, True, True, True]))
            segments = list(control_segments(path, .05))
        self.assertEqual(len(segments), 3)
        for (values, _), ids in zip(segments, ([0, 1], [3, 4], [5, 6]), strict=True):
            np.testing.assert_allclose(values[:, 0], ids)

    def test_reset_cache_preserves_all_reference_rows_and_mixes_one_quarter(self):
        official = np.tile(np.arange(7)[:, None], (1, 23)).astype(np.float32)
        verified = np.tile(np.arange(20, 23)[:, None], (1, 23)).astype(np.float32)
        cache = mixed_grasp_cache(official, verified, seed=1)
        self.assertEqual(cache.shape, (28, 23))
        np.testing.assert_array_equal(cache[:21], np.tile(official, (3, 1)))
        self.assertEqual(sorted(np.unique(cache[21:, 0], return_counts=True)[1]), [2, 2, 3])
        np.testing.assert_array_equal(cache, mixed_grasp_cache(official, verified, seed=1))
        with self.assertRaises(ValueError):
            mixed_grasp_cache(official, verified[:0], seed=1)

    def test_critic_and_video_features_agree_in_palm_frame_and_ignore_quaternion_sign(self):
        q = torch.linspace(-1., 1., 16).reshape(1, -1)
        local_pos = torch.tensor([[.01, .02, .03]])
        local_quat = torch.tensor([[.6, .8, 0., 0.]])
        palm_quat = torch.tensor([.5, .5, .5, .5])
        frame = torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
        origin = torch.tensor([0., 0., .25])
        critic = torch.zeros((1, 119))
        critic[:, 32:48] = q
        critic[:, 102:105] = local_pos @ frame.T + origin
        critic[:, 109:113] = -quat_mul(palm_quat, local_quat)
        expected = motion_features(q, local_pos, local_quat)
        torch.testing.assert_close(p1_critic_features(critic, origin, frame, palm_quat), expected)
        torch.testing.assert_close(motion_features(q, local_pos, -local_quat), expected)
        with self.assertRaises(ValueError):
            p1_critic_features(critic[:, :-1], origin, frame, palm_quat)

    def test_reward_is_bounded_by_task_scale_and_excludes_reset_pairs(self):
        result = motion_bonus(torch.tensor([0., 30., 30.]), torch.tensor([-2., 4., 0.]),
                              torch.tensor([False, True, False]))
        torch.testing.assert_close(result, torch.tensor([.1, 0., .2]))
        self.assertEqual(motion_bonus(torch.ones(2), torch.zeros(2), torch.zeros(2).bool()).sum(), 0)

    def test_replay_summary_separates_initial_rejections_from_replayed_failures(self):
        result = replay_summary([
            {"reason": "initial_below_drop_height"},
            {"reason": "ball_displacement_gt_2cm", "initial_contact": True,
             "initial_penetration_gt_3mm": True, "joint_error_gt_0p1rad": True},
            {"reason": "passed", "initial_contact": True,
             "initial_penetration_gt_3mm": True, "joint_error_gt_0p1rad": False},
        ])
        self.assertEqual(result["candidates"], 3)
        self.assertEqual(result["passed"], 1)
        self.assertEqual(result["reasons"]["initial_below_drop_height"], 1)
        self.assertEqual(result["replayed_failed"], 1)
        self.assertEqual(result["failed_with_initial_penetration_gt_3mm"], 1)
        self.assertEqual(result["failed_with_joint_error_gt_0p1rad"], 1)

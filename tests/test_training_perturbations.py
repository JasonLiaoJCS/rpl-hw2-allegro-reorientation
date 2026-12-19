import unittest
import torch

from hw2_dexhand.student.training_perturbations import OneStepCommandDelay


class CommandLatencyTests(unittest.TestCase):
    def test_consecutive_delays_are_a_lag_not_a_frozen_command(self):
        delay = OneStepCommandDelay(1.)
        a, b, c = torch.ones(2, 16), torch.full((2, 16), 2.), torch.full((2, 16), 3.)
        self.assertTrue(torch.equal(delay(a), torch.zeros_like(a)))
        self.assertTrue(torch.equal(delay(b), a))
        self.assertTrue(torch.equal(delay(c), b))

    def test_reset_does_not_replay_a_previous_episode(self):
        delay = OneStepCommandDelay(1.)
        delay(torch.ones(2, 16))
        delay.reset(torch.tensor([0]))
        actual = delay(torch.full((2, 16), 2.))
        self.assertTrue(torch.equal(actual[0], torch.zeros(16)))
        self.assertTrue(torch.equal(actual[1], torch.ones(16)))

    def test_no_latency_returns_the_current_request(self):
        actions = torch.randn(2, 16)
        self.assertTrue(torch.equal(OneStepCommandDelay(0.)(actions), actions))


if __name__ == '__main__':
    unittest.main()

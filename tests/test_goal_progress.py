"""Targeted tests for hw2_dexhand.student.rewards.goal_progress, without a simulator.

The term's inputs (current error and goal command) are replaced by plain tensors, so these tests
check only the term's own logic: sign, first call, goal change masking per row, and the clip.
"""

from __future__ import annotations

import unittest

import torch

from hw2_dexhand.student.rewards import goal_progress


class _Goal:
    def __init__(self, command):
        self.command = command


def make_term(clip: float = 0.25) -> tuple[goal_progress, dict]:
    term = object.__new__(goal_progress)
    state = {"error": None, "goal": None}
    term._clip = clip
    term._previous_error = None
    term._previous_goal = None
    term._device = torch.device("cpu")
    term._error = lambda env: state["error"]
    term._goal_term = lambda env: _Goal(state["goal"])
    return term, state


def step(term, state, error, goal):
    state["error"] = torch.tensor(error, dtype=torch.float32)
    state["goal"] = torch.tensor(goal, dtype=torch.float32)
    return term(type("Env", (), {"num_envs": len(error)})())


GOAL_A = [1.0, 0.0, 0.0, 0.0]
GOAL_B = [0.0, 1.0, 0.0, 0.0]


def test_first_call_pays_nothing():
    term, state = make_term()
    assert torch.equal(step(term, state, [1.0, 2.0], [GOAL_A, GOAL_A]), torch.zeros(2))


def test_moving_toward_the_goal_is_positive_and_away_negative():
    term, state = make_term()
    step(term, state, [1.0, 1.0], [GOAL_A, GOAL_A])
    reward = step(term, state, [0.9, 1.1], [GOAL_A, GOAL_A])
    assert torch.allclose(reward, torch.tensor([0.1, -0.1]), atol=1e-6)


def test_holding_still_pays_nothing():
    term, state = make_term()
    step(term, state, [0.7], [GOAL_A])
    assert torch.equal(step(term, state, [0.7], [GOAL_A]), torch.zeros(1))


def test_goal_change_is_masked_per_row_and_restarts_the_reference():
    term, state = make_term()
    step(term, state, [0.3, 0.3], [GOAL_A, GOAL_A])
    # Row 0 got a new goal (success or reset): its error jumps, which is not the policy's doing.
    reward = step(term, state, [2.5, 0.2], [GOAL_B, GOAL_A])
    assert torch.allclose(reward, torch.tensor([0.0, 0.1]), atol=1e-6)
    # The next step compares against the new goal's error.
    reward = step(term, state, [2.4, 0.2], [GOAL_B, GOAL_A])
    assert torch.allclose(reward, torch.tensor([0.1, 0.0]), atol=1e-6)


def test_clip_bounds_glitches():
    term, state = make_term(clip=0.25)
    step(term, state, [3.0, 0.0], [GOAL_A, GOAL_A])
    reward = step(term, state, [1.0, 2.0], [GOAL_A, GOAL_A])
    assert torch.allclose(reward, torch.tensor([0.25, -0.25]))


def load_tests(loader, suite, pattern):
    """Keep the existing function tests visible to standard unittest discovery."""
    del loader, pattern
    suite.addTests(unittest.FunctionTestCase(test) for name, test in sorted(globals().items())
                   if name.startswith('test_') and callable(test))
    return suite

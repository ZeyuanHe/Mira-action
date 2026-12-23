"""Offline checks for the solver's convergence and gripper readout."""

import math
import unittest

import numpy as np

from mira_action.solver.actions import supported_actions
from mira_action.solver.optimizer import Gate


class Solver(unittest.TestCase):
    def test_convergence(self):
        gate = Gate(0.03)
        self.assertEqual(next(i for i in range(200) if gate.update(i, 1.0, True)), 60)
        for stable, loss, steps in [
            (True, lambda i: math.exp(-0.01 * i), 161),
            (False, lambda i: 1.0, 161),
            (True, lambda i: 1.0 if i < 45 else 0.8 * math.exp(-0.01 * (i - 45)), 81),
        ]:
            gate = Gate(0.03)
            self.assertFalse(any(gate.update(i, loss(i), stable) for i in range(steps)))

    def test_gripper_readout(self):
        names = [
            f"{side}_{joint}"
            for side in ("left", "right")
            for joint in [*(f"joint_{j}" for j in range(1, 7)), "gripper_1", "gripper_2"]
        ]
        q = np.zeros((3, 16))
        q[1, [6, 7, 14, 15]] = [-0.01, 0.045, 0.045, -0.01]
        q[2, [0, 8]] = [0.5, -0.25]
        support = [[0] * 4, [3, 9, 3, 2], [0] * 4]
        actions, _ = supported_actions(q, names, support)
        np.testing.assert_allclose(actions[1:, [6, 13]], [[0.75, 1.0], [0.75, 1.0]])
        np.testing.assert_equal(actions[2, [0, 7]], [0.5, -0.25])

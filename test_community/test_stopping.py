# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from unittest.mock import patch

import torch
from botorch.utils.testing import BotorchTestCase, MockModel, MockPosterior
from botorch_community.acquisition.ei_puc import ExpectedImprovementPerUnitCost
from botorch_community.acquisition.log_ei_puc import LogExpectedImprovementPerUnitCost
from botorch_community.stopping import evaluate_stopping


class TestCostAwareStopping(BotorchTestCase):
    def setUp(self):
        super().setUp()
        self.X = torch.zeros(3, 1, dtype=torch.double, device=self.device)
        self.model = MockModel(
            MockPosterior(self.X.unsqueeze(-1), torch.ones_like(self.X.unsqueeze(-1)))
        )

    def test_thresholds_and_empty_set(self):
        for cost, should_stop in ((0.1, False), (1.0, True)):
            acq = LogExpectedImprovementPerUnitCost(self.model, 0, cost_scale=cost)
            decision = evaluate_stopping(acq, self.X)
            self.assertEqual(decision.should_stop, should_stop)
            self.assertEqual(decision.num_candidates, 3)
        empty = evaluate_stopping(acq, self.X[:0])
        self.assertTrue(empty.should_stop)
        self.assertEqual(empty.max_log_eipc, float("-inf"))
        with patch.object(acq, "forward", return_value=self.X.new_zeros(3)):
            self.assertTrue(evaluate_stopping(acq, self.X).should_stop)

    def test_invalid_policy_and_values(self):
        inv = LogExpectedImprovementPerUnitCost(self.model, 0, inverse_cost=True)
        with self.assertRaisesRegex(ValueError, "inverse_cost=False"):
            evaluate_stopping(inv, self.X)
        with self.assertRaises(TypeError):
            evaluate_stopping(ExpectedImprovementPerUnitCost(self.model, 0), self.X)
        acq = LogExpectedImprovementPerUnitCost(self.model, 0)
        with self.assertRaisesRegex(ValueError, "shape"):
            evaluate_stopping(acq, self.X.unsqueeze(-1))
        for value in (float("nan"), float("inf")):
            with patch.object(
                acq, "forward", return_value=self.X.new_full((3,), value)
            ):
                with self.assertRaisesRegex(ValueError, "Invalid"):
                    evaluate_stopping(acq, self.X)

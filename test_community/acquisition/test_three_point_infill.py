#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.utils.testing import BotorchTestCase
from botorch_community.acquisition.signed_confidence_bound import SignedConfidenceBound
from botorch_community.acquisition.three_point_infill import (
    optimize_acqf_three_point_infill,
)
from gpytorch.mlls import ExactMarginalLogLikelihood


class TestOptimizeAcqfThreePointInfill(BotorchTestCase):
    B_VALUES = (0.0, 1.0, -1.0)

    def _make_model(self, dtype: torch.dtype, fit: bool = False) -> SingleTaskGP:
        torch.manual_seed(0)
        train_X = torch.rand(10, 2, device=self.device, dtype=dtype)
        train_Y = torch.sin(3 * train_X).sum(dim=-1, keepdim=True)
        model = SingleTaskGP(train_X, train_Y)
        if fit:
            mll = ExactMarginalLogLikelihood(model.likelihood, model)
            fit_gpytorch_mll(mll)
        model.eval()
        return model

    def _bounds(self, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor([[0.0, 0.0], [1.0, 1.0]], device=self.device, dtype=dtype)

    def _non_unit_bounds(self) -> torch.Tensor:
        return torch.tensor(
            [[-2.0, 0.5], [-1.0, 3.0]], device=self.device, dtype=torch.double
        )

    def test_returns_candidates_and_values_in_b_order(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        candidates, values = optimize_acqf_three_point_infill(
            model=model, bounds=bounds
        )
        self.assertEqual(candidates.shape, torch.Size([3, 2]))
        self.assertEqual(values.shape, torch.Size([3]))
        for i, b in enumerate(self.B_VALUES):
            with self.subTest(b=b):
                acqf = SignedConfidenceBound(model=model, b=b)
                value = acqf(candidates[i].reshape(1, 1, 2))
                self.assertAllClose(values[i], value.reshape(()), atol=1e-8, rtol=0)

    def test_candidates_within_bounds(self):
        for dtype in (torch.float, torch.double):
            with self.subTest(dtype=dtype):
                model = self._make_model(dtype)
                bounds = self._bounds(dtype)
                candidates, _ = optimize_acqf_three_point_infill(
                    model=model, bounds=bounds
                )
                self.assertTrue((candidates >= bounds[0]).all())
                self.assertTrue((candidates <= bounds[1]).all())

    def test_candidates_within_non_unit_bounds(self):
        model = self._make_model(torch.double)
        bounds = self._non_unit_bounds()
        candidates, _ = optimize_acqf_three_point_infill(model=model, bounds=bounds)
        self.assertEqual(candidates.shape, torch.Size([3, 2]))
        self.assertTrue(((bounds[0] <= candidates) & (candidates <= bounds[1])).all())

    def test_each_criterion_is_near_grid_optimum(self):
        model = self._make_model(torch.double, fit=True)
        for bounds in (self._bounds(torch.double), self._non_unit_bounds()):
            _, values = optimize_acqf_three_point_infill(model=model, bounds=bounds)
            axes = [
                torch.linspace(
                    lower, upper, 101, device=self.device, dtype=bounds.dtype
                )
                for lower, upper in bounds.T
            ]
            grid = torch.cartesian_prod(*axes).unsqueeze(-2)
            for i, b in enumerate(self.B_VALUES):
                with self.subTest(bounds=bounds, b=b):
                    grid_best = SignedConfidenceBound(model=model, b=b)(grid).max()
                    self.assertGreaterEqual(values[i].item(), grid_best.item() - 1e-3)

    def test_same_seed_gives_same_result(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        torch.manual_seed(1234)
        first_candidates, first_values = optimize_acqf_three_point_infill(
            model=model, bounds=bounds
        )
        torch.manual_seed(1234)
        second_candidates, second_values = optimize_acqf_three_point_infill(
            model=model, bounds=bounds
        )
        self.assertTrue(torch.equal(first_candidates, second_candidates))
        self.assertTrue(torch.equal(first_values, second_values))

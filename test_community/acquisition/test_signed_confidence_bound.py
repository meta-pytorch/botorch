#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
from botorch.acquisition.analytic import PosteriorMean, UpperConfidenceBound
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.utils.testing import BotorchTestCase
from botorch_community.acquisition.signed_confidence_bound import SignedConfidenceBound


class TestSignedConfidenceBound(BotorchTestCase):
    def _make_model(self, dtype: torch.dtype) -> SingleTaskGP:
        torch.manual_seed(0)
        train_X = torch.rand(10, 2, device=self.device, dtype=dtype)
        train_Y = torch.sin(3 * train_X).sum(dim=-1, keepdim=True)
        model = SingleTaskGP(train_X, train_Y)
        model.eval()
        return model

    def test_matches_posterior_formula(self):
        model = self._make_model(torch.double)
        X = torch.rand(5, 1, 2, device=self.device, dtype=torch.double)
        posterior = model.posterior(X)
        mean = posterior.mean.reshape(-1)
        sigma = posterior.variance.reshape(-1).sqrt()
        for b in (0.0, 1.0, -1.0, 0.3):
            with self.subTest(b=b):
                acqf = SignedConfidenceBound(model=model, b=b)
                values = acqf(X)
                self.assertAllClose(values, b * sigma - mean, atol=1e-12, rtol=0)

    def test_accepts_tensor_b(self):
        model = self._make_model(torch.double)
        X = torch.rand(5, 1, 2, device=self.device, dtype=torch.double)
        from_float = SignedConfidenceBound(model=model, b=-1.0)(X)
        from_tensor = SignedConfidenceBound(
            model=model, b=torch.tensor(-1.0, device=self.device)
        )(X)
        self.assertAllClose(from_tensor, from_float, atol=1e-10, rtol=0)

    def test_matches_core_criteria(self):
        model = self._make_model(torch.double)
        X = torch.rand(5, 1, 2, device=self.device, dtype=torch.double)
        posterior_mean = PosteriorMean(model=model, maximize=False)(X)
        ucb = UpperConfidenceBound(model=model, beta=1.0, maximize=False)(X)
        signed_zero = SignedConfidenceBound(model=model, b=0.0)(X)
        signed_one = SignedConfidenceBound(model=model, b=1.0)(X)
        self.assertAllClose(signed_zero, posterior_mean, atol=1e-10, rtol=0)
        self.assertAllClose(signed_one, ucb, atol=1e-10, rtol=0)

    def test_negative_one_is_finite(self):
        model = self._make_model(torch.double)
        X = torch.rand(20, 1, 2, device=self.device, dtype=torch.double)
        values = SignedConfidenceBound(model=model, b=-1.0)(X)
        self.assertTrue(torch.isfinite(values).all())

    def test_input_and_output_shapes(self):
        for dtype in (torch.float, torch.double):
            with self.subTest(dtype=dtype):
                model = self._make_model(dtype)
                acqf = SignedConfidenceBound(model=model, b=1.0)
                X = torch.rand(3, 1, 2, device=self.device, dtype=dtype)
                self.assertEqual(acqf(X).shape, torch.Size([3]))
                X = torch.rand(2, 4, 1, 2, device=self.device, dtype=dtype)
                self.assertEqual(acqf(X).shape, torch.Size([2, 4]))

    def test_rejects_q_greater_than_one(self):
        model = self._make_model(torch.double)
        X = torch.rand(3, 2, 2, device=self.device, dtype=torch.double)
        acqf = SignedConfidenceBound(model=model, b=1.0)
        with self.assertRaises(AssertionError):
            acqf(X)

    def test_float32_model_returns_float32_values(self):
        model = self._make_model(torch.float32)
        X = torch.rand(3, 1, 2, device=self.device, dtype=torch.float32)
        values = SignedConfidenceBound(model=model, b=0.3)(X)
        self.assertEqual(values.dtype, torch.float32)

    def test_optimize_acqf_returns_candidate_in_bounds(self):
        bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], device=self.device)
        for dtype in (torch.float, torch.double):
            model = self._make_model(dtype)
            bounds_dtype = bounds.to(dtype=dtype)
            for b in (0.0, 1.0, -1.0):
                with self.subTest(dtype=dtype, b=b):
                    acqf = SignedConfidenceBound(model=model, b=b)
                    candidate, value = optimize_acqf(
                        acq_function=acqf,
                        bounds=bounds_dtype,
                        q=1,
                        num_restarts=2,
                        raw_samples=16,
                    )
                    self.assertEqual(candidate.shape, torch.Size([1, 2]))
                    self.assertTrue(torch.isfinite(value).all())
                    self.assertTrue((candidate >= bounds_dtype[0]).all())
                    self.assertTrue((candidate <= bounds_dtype[1]).all())

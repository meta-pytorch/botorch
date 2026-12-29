# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch
from botorch.acquisition.analytic import _log_ei_helper, LogExpectedImprovement
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Log
from botorch.utils.testing import BotorchTestCase, MockModel, MockPosterior
from botorch_community.acquisition.ei_puc import ExpectedImprovementPerUnitCost
from botorch_community.acquisition.log_ei_puc import LogExpectedImprovementPerUnitCost
from botorch_community.acquisition.pbgi import (
    _GaussianReservationValue,
    PandoraBoxGittinsIndex,
)


class TestCostAwareAcquisition(BotorchTestCase):
    def test_lognormal_moments_and_shapes(self):
        for dtype in (torch.float32, torch.float64):
            for shape in ((5,), (2, 3)):
                X = torch.zeros(*shape, 1, 1, dtype=dtype, device=self.device)
                mean = torch.full_like(X, 0.4)
                model = MockModel(MockPosterior(mean, torch.ones_like(X)))
                cost_model = MockModel(MockPosterior(mean, 0.8 * torch.ones_like(X)))
                # A batched incumbent must not produce a spurious outer product.
                best_f = X.new_zeros(shape[-1])
                log_ei = LogExpectedImprovement(model, 0.0)(X)
                exp_acq = LogExpectedImprovementPerUnitCost(
                    model, best_f, log_cost_model=cost_model, cost_scale=0.2
                )
                inv_acq = LogExpectedImprovementPerUnitCost(
                    model,
                    best_f,
                    log_cost_model=cost_model,
                    cost_scale=0.2,
                    inverse_cost=True,
                )
                self.assertEqual(exp_acq(X).shape, torch.Size(shape))
                self.assertAllClose(exp_acq(X), log_ei - 0.8 - math.log(0.2))
                self.assertAllClose(inv_acq(X), log_ei - math.log(0.2))
                ei = ExpectedImprovementPerUnitCost(
                    model, best_f, log_cost_model=cost_model, cost_scale=0.2
                )
                self.assertAllClose(ei(X), exp_acq(X).exp())

    def test_known_cost_and_unit_cost(self):
        X = torch.rand(4, 1, 2, dtype=torch.double, device=self.device)
        m = MockModel(MockPosterior(X[..., :1], torch.ones_like(X[..., :1])))
        base = LogExpectedImprovement(m, 0)(X)
        self.assertAllClose(LogExpectedImprovementPerUnitCost(m, 0)(X), base)

        def cost(x):
            return 0.5 + x[..., 0].square()

        acq = LogExpectedImprovementPerUnitCost(m, 0, cost=cost)
        self.assertAllClose(acq(X), base - cost(X.squeeze(-2)).log())

    def test_lognormal_matches_untransformed_posterior_mean(self):
        X = torch.linspace(0, 1, 5, dtype=torch.double, device=self.device)[:, None]
        costs = (2 * X).exp()
        raw = SingleTaskGP(X, costs.log(), outcome_transform=None)
        transformed = SingleTaskGP(X, costs, outcome_transform=Log())
        raw.eval()
        transformed.eval()
        test_X = X + 0.03
        p = raw.posterior(test_X)
        self.assertAllClose(
            transformed.posterior(test_X).mean,
            (p.mean + 0.5 * p.variance).exp(),
        )

    def test_root_residual_and_cost_monotonicity(self):
        for dtype in (torch.float32, torch.float64):
            mean = torch.linspace(-2, 2, 9, dtype=dtype, device=self.device)
            sigma = torch.linspace(0.2, 2, 9, dtype=dtype, device=self.device)
            log_cost = torch.linspace(-30, 3, 9, dtype=dtype, device=self.device)
            g = _GaussianReservationValue.apply(mean, sigma, log_cost)
            residual = _log_ei_helper((mean - g) / sigma) + sigma.log() - log_cost
            self.assertAllClose(residual, torch.zeros_like(residual), atol=1e-4)
            more_expensive = _GaussianReservationValue.apply(mean, sigma, log_cost + 1)
            self.assertTrue((more_expensive < g).all())

    def test_implicit_gradient(self):
        # Includes costs in the far tail and a region where the root is below mu.
        args = tuple(
            t.to(self.device).requires_grad_()
            for t in (
                torch.tensor([-2.0, 0.4, 1.2], dtype=torch.double),
                torch.tensor([0.3, 0.8, 1.5], dtype=torch.double),
                torch.tensor([-20.0, -3.0, 1.0], dtype=torch.double),
            )
        )
        self.assertTrue(torch.autograd.gradcheck(_GaussianReservationValue.apply, args))

    def test_direction_batching_and_matching(self):
        X = torch.zeros(2, 3, 1, 1, dtype=torch.double, device=self.device)
        mean = torch.linspace(-1, 1, 6, dtype=torch.double, device=self.device).view_as(
            X
        )
        model = MockModel(MockPosterior(mean, torch.ones_like(mean)))
        negative = MockModel(MockPosterior(-mean, torch.ones_like(mean)))
        log_cost_model = MockModel(MockPosterior(mean, 0.4 * torch.ones_like(mean)))
        for direction, m in ((True, model), (False, negative)):
            pbgi = PandoraBoxGittinsIndex(
                m, log_cost_model=log_cost_model, maximize=direction
            )
            values = pbgi(X)
            self.assertEqual(values.shape, torch.Size([2, 3]))
            expected = PandoraBoxGittinsIndex(model, log_cost_model=log_cost_model)(X)
            self.assertAllClose(values, expected)
            for best in (-3.0, 0.0, 3.0):
                incumbent = best if direction else -best
                log_eipc = LogExpectedImprovementPerUnitCost(
                    m, incumbent, log_cost_model=log_cost_model, maximize=direction
                )(X)
                self.assertTrue(torch.equal(values <= best, log_eipc <= 0))

    def test_real_gp_candidate_gradients(self):
        X = torch.linspace(0, 1, 5, dtype=torch.double, device=self.device)[:, None]
        objective = SingleTaskGP(X, X.sin(), train_Yvar=torch.full_like(X, 1e-6))
        log_cost_model = SingleTaskGP(X, 2 * X, train_Yvar=torch.full_like(X, 1e-6))
        objective.eval()
        log_cost_model.eval()
        candidate = X.new_tensor([[[0.23]], [[0.67]]]).requires_grad_()
        for acq in (
            PandoraBoxGittinsIndex(
                objective, log_cost_model=log_cost_model, cost_scale=0.01
            ),
            LogExpectedImprovementPerUnitCost(
                objective, 0.6, log_cost_model=log_cost_model, cost_scale=0.01
            ),
        ):
            self.assertTrue(torch.autograd.gradcheck(acq, (candidate,), atol=1e-4))

    def test_model_batches(self):
        X = torch.linspace(0, 1, 5, dtype=torch.double, device=self.device)[:, None]
        batch_X = X.expand(2, 5, 1)
        batch_Y = torch.stack((X.sin(), X.cos()))
        m = SingleTaskGP(batch_X, batch_Y)
        m.eval()
        test_X = X[:4, None, None, :]
        a = LogExpectedImprovementPerUnitCost(m, batch_Y.amax(dim=-2).squeeze(-1))
        self.assertEqual(a(test_X).shape, torch.Size([4, 2]))
        self.assertEqual(PandoraBoxGittinsIndex(m)(test_X).shape, torch.Size([4, 2]))

    def test_invalid_costs_and_q(self):
        X = torch.zeros(2, 1, 1, dtype=torch.double, device=self.device)
        m = MockModel(MockPosterior(X, torch.ones_like(X)))
        for scale in (0, -1, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "cost_scale"):
                PandoraBoxGittinsIndex(m, cost_scale=scale)
        with self.assertRaisesRegex(ValueError, "either"):
            LogExpectedImprovementPerUnitCost(m, 0, cost=lambda x: 1, log_cost_model=m)
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "strictly positive"):
                LogExpectedImprovementPerUnitCost(m, 0, cost=lambda x: value)(X)
        with self.assertRaises(AssertionError):
            PandoraBoxGittinsIndex(m)(X.expand(2, 2, 1))

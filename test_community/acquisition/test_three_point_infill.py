#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import inspect
from decimal import Decimal

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.utils.testing import BotorchTestCase
from botorch_community.acquisition.signed_confidence_bound import SignedConfidenceBound
from botorch_community.acquisition.three_point_infill import (
    optimize_acqf_three_point_infill,
    ThreePointInfillResult,
)
from gpytorch.mlls import ExactMarginalLogLikelihood


class TestOptimizeAcqfThreePointInfill(BotorchTestCase):
    B_VALUES = (0.0, 1.0, -1.0)

    def _make_model(
        self, dtype: torch.dtype, fit: bool = False, seed: int = 0
    ) -> SingleTaskGP:
        torch.manual_seed(seed)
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

    def _unit(self, points: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
        return (points - bounds[0]) / (bounds[1] - bounds[0])

    def _optimize(
        self, model: SingleTaskGP, bounds: torch.Tensor, **kwargs
    ) -> ThreePointInfillResult:
        torch.manual_seed(1234)
        return optimize_acqf_three_point_infill(model=model, bounds=bounds, **kwargs)

    def test_returns_candidates_and_values_in_b_order(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        result = optimize_acqf_three_point_infill(model=model, bounds=bounds)
        candidates = result.criterion_candidates
        values = result.criterion_values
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
                result = optimize_acqf_three_point_infill(model=model, bounds=bounds)
                candidates = result.criterion_candidates
                self.assertTrue((candidates >= bounds[0]).all())
                self.assertTrue((candidates <= bounds[1]).all())

    def test_candidates_within_non_unit_bounds(self):
        model = self._make_model(torch.double)
        bounds = self._non_unit_bounds()
        result = optimize_acqf_three_point_infill(model=model, bounds=bounds)
        candidates = result.criterion_candidates
        self.assertEqual(candidates.shape, torch.Size([3, 2]))
        self.assertTrue(((bounds[0] <= candidates) & (candidates <= bounds[1])).all())

    def test_each_criterion_is_near_grid_optimum(self):
        model = self._make_model(torch.double, fit=True)
        for bounds in (self._bounds(torch.double), self._non_unit_bounds()):
            values = optimize_acqf_three_point_infill(
                model=model, bounds=bounds
            ).criterion_values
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
        first = optimize_acqf_three_point_infill(model=model, bounds=bounds)
        torch.manual_seed(1234)
        second = optimize_acqf_three_point_infill(model=model, bounds=bounds)
        self.assertTrue(
            torch.equal(first.criterion_candidates, second.criterion_candidates)
        )
        self.assertTrue(torch.equal(first.criterion_values, second.criterion_values))

    def test_full_tolerance_merges_all_criteria(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        result = self._optimize(model, bounds, tolerance=1.0)
        self.assertIsInstance(result, ThreePointInfillResult)
        self.assertEqual(result.criteria, ((0.0, 1.0, -1.0),))
        self.assertEqual(result.candidates.shape, torch.Size([1, 2]))
        self.assertTrue(
            torch.equal(result.candidates[0], result.criterion_candidates[0])
        )
        self.assertTrue(torch.equal(result.values, result.criterion_values[:1]))

    def test_zero_width_coordinate_merges_without_nan(self):
        model = self._make_model(torch.double)
        bounds = torch.tensor(
            [[0.0, 0.5], [1.0, 0.5]], device=self.device, dtype=torch.double
        )
        result = self._optimize(model, bounds, tolerance=1.0)
        self.assertEqual(result.criteria, ((0.0, 1.0, -1.0),))
        self.assertEqual(result.candidates.shape, torch.Size([1, 2]))
        self.assertTrue(
            torch.equal(result.candidates[0], result.criterion_candidates[0])
        )

    def test_zero_tolerance_keeps_distinct_criteria(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        result = self._optimize(model, bounds, tolerance=0.0)
        unit = self._unit(result.criterion_candidates, bounds)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            with self.subTest(i=i, j=j):
                self.assertGreater((unit[i] - unit[j]).abs().max().item(), 0.0)
        self.assertEqual(result.criteria, ((0.0,), (1.0,), (-1.0,)))
        self.assertTrue(torch.equal(result.candidates, result.criterion_candidates))
        self.assertTrue(torch.equal(result.values, result.criterion_values))

    def test_tie_breaks_to_earliest_row(self):
        model = self._make_model(torch.double, seed=110)
        bounds = self._bounds(torch.double)
        result = self._optimize(model, bounds, tolerance=0.0)
        unit = self._unit(result.criterion_candidates, bounds)
        d01 = (unit[0] - unit[1]).abs().max().item()
        d02 = (unit[0] - unit[2]).abs().max().item()
        d12 = (unit[1] - unit[2]).abs().max().item()
        self.assertGreater(d01, max(d02, d12))
        self.assertLess(d12, d02)

        tied = self._optimize(model, bounds, tolerance=max(d02, d12))
        self.assertEqual(tied.criteria, ((0.0, -1.0), (1.0,)))

    def test_default_tolerance_is_one_e_minus_three(self):
        signature = inspect.signature(optimize_acqf_three_point_infill)
        self.assertEqual(signature.parameters["tolerance"].default, 1e-3)
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        default = self._optimize(model, bounds)
        explicit = self._optimize(model, bounds, tolerance=1e-3)
        self.assertTrue(torch.equal(default.candidates, explicit.candidates))
        self.assertTrue(torch.equal(default.values, explicit.values))
        self.assertEqual(default.criteria, explicit.criteria)
        self.assertTrue(
            torch.equal(default.criterion_candidates, explicit.criterion_candidates)
        )
        self.assertTrue(
            torch.equal(default.criterion_values, explicit.criterion_values)
        )
        merged = self._optimize(model, bounds, tolerance=1.0)
        self.assertNotEqual(merged.criteria, default.criteria)

    def test_gap_equal_to_tolerance_merges_criteria(self):
        model = self._make_model(torch.double, fit=True)
        for bounds in (self._bounds(torch.double), self._non_unit_bounds()):
            with self.subTest(bounds=bounds):
                distinct = self._optimize(model, bounds, tolerance=0.0)
                unit = self._unit(distinct.criterion_candidates[:2], bounds)
                gap = (unit[0] - unit[1]).abs().max().item()
                self.assertGreater(gap, 0.0)

                at_gap = self._optimize(model, bounds, tolerance=gap)
                self.assertTrue(
                    any(0.0 in row and 1.0 in row for row in at_gap.criteria)
                )

                below_gap = self._optimize(model, bounds, tolerance=gap * (1 - 1e-6))
                self.assertFalse(
                    any(0.0 in row and 1.0 in row for row in below_gap.criteria)
                )

    def test_invalid_tolerance_raises(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        for tolerance in (
            -1.0,
            float("nan"),
            "0.1",
            None,
            True,
            False,
            np.bool_(True),
            np.array(True),
            np.array([True]),
            torch.tensor(True),
            torch.tensor(False),
            np.array([1e-3, 1e-3]),
            np.array([1e-3]),
            np.array([[1e-3]]),
            torch.tensor([1e-3, 1e-3]),
            torch.tensor([1e-3]),
            torch.tensor([[1e-3]]),
            Decimal("NaN"),
            Decimal("-1"),
            1 + 0j,
            np.complex128(1 + 0j),
            torch.tensor(1 + 0j),
            10**400,
        ):
            with self.subTest(tolerance=tolerance):
                with self.assertRaisesRegex(
                    ValueError, r"^tolerance must be a non-negative number\.$"
                ):
                    optimize_acqf_three_point_infill(
                        model=model, bounds=bounds, tolerance=tolerance
                    )

    def test_accepts_real_scalar_tolerances(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        for tolerance in (
            1e-3,
            np.float32(1e-3),
            torch.tensor(1e-3),
            np.array(1e-3),
            Decimal("0.001"),
        ):
            with self.subTest(tolerance=tolerance):
                result = self._optimize(model, bounds, tolerance=tolerance)
                expected = self._optimize(model, bounds, tolerance=float(tolerance))
                self.assertEqual(result.criteria, expected.criteria)
        for tolerance in (
            1.0,
            np.float32(1.0),
            torch.tensor(1.0),
            np.array(1.0),
            Decimal("1.0"),
        ):
            with self.subTest(tolerance=tolerance):
                result = self._optimize(model, bounds, tolerance=tolerance)
                expected = self._optimize(model, bounds, tolerance=float(tolerance))
                self.assertEqual(result.criteria, expected.criteria)
                self.assertEqual(result.criteria, ((0.0, 1.0, -1.0),))

    def test_converted_tolerance_is_exact_at_the_gaps(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        distinct = self._optimize(model, bounds, tolerance=0.0)
        unit = self._unit(distinct.criterion_candidates, bounds)
        d01 = (unit[0] - unit[1]).abs().max().item()
        d02 = (unit[0] - unit[2]).abs().max().item()
        self.assertLess(d02, d01)
        below_d01 = float(np.nextafter(d01, 0.0))
        self.assertLess(below_d01, d01)

        for value in (d02, below_d01):
            self.assertEqual(float(Decimal(repr(value))), value)
            for tolerance in (
                value,
                np.float64(value),
                torch.tensor(value, dtype=torch.float64),
                np.array(value, dtype=np.float64),
                Decimal(repr(value)),
            ):
                with self.subTest(value=value, tolerance=tolerance):
                    result = self._optimize(model, bounds, tolerance=tolerance)
                    self.assertEqual(result.criteria, ((0.0, -1.0), (1.0,)))

    def test_skipped_criterion_keeps_its_own_row(self):
        model = self._make_model(torch.double, seed=1)
        bounds = self._bounds(torch.double)
        distinct = self._optimize(model, bounds, tolerance=0.0)
        unit = self._unit(distinct.criterion_candidates, bounds)
        d01 = (unit[0] - unit[1]).abs().max().item()
        d02 = (unit[0] - unit[2]).abs().max().item()
        self.assertLess(d01, d02)

        result = self._optimize(model, bounds, tolerance=d01)
        self.assertEqual(result.criteria, ((0.0, 1.0), (-1.0,)))
        self.assertTrue(
            torch.equal(result.candidates, result.criterion_candidates[[0, 2]])
        )
        self.assertTrue(torch.equal(result.values, result.criterion_values[[0, 2]]))

    def test_rows_are_distinct_and_cover_every_criterion(self):
        model = self._make_model(torch.double)
        for bounds in (self._bounds(torch.double), self._non_unit_bounds()):
            for tolerance in (0.0, 1e-3, 1.0):
                with self.subTest(bounds=bounds, tolerance=tolerance):
                    result = self._optimize(model, bounds, tolerance=tolerance)
                    num_rows = result.candidates.shape[0]
                    self.assertEqual(len(result.criteria), num_rows)
                    self.assertEqual(
                        sorted(b for row in result.criteria for b in row),
                        sorted(self.B_VALUES),
                    )
                    unit = self._unit(result.candidates, bounds)
                    for i in range(num_rows):
                        for j in range(i + 1, num_rows):
                            self.assertGreater(
                                (unit[i] - unit[j]).abs().max().item(), tolerance
                            )

    def test_inequality_constraint_excludes_all_unconstrained_optima(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        unconstrained = self._optimize(model, bounds)
        self.assertTrue((unconstrained.criterion_candidates[:, 0] > 0.6).all())

        constrained = self._optimize(
            model,
            bounds,
            inequality_constraints=[
                (
                    torch.tensor([0], device=self.device),
                    torch.tensor([-1.0], device=self.device, dtype=torch.double),
                    -0.6,
                )
            ],
        )
        self.assertTrue((constrained.criterion_candidates[:, 0] <= 0.6 + 1e-6).all())

    def test_equality_constraint_fixes_second_coordinate(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        result = self._optimize(
            model,
            bounds,
            equality_constraints=[
                (
                    torch.tensor([1], device=self.device),
                    torch.tensor([1.0], device=self.device, dtype=torch.double),
                    0.3,
                )
            ],
        )
        self.assertAllClose(
            result.criterion_candidates[:, 1],
            torch.tensor([0.3, 0.3, 0.3], device=self.device, dtype=torch.double),
            atol=1e-6,
            rtol=0,
        )

    def test_fixed_feature_pins_first_coordinate(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        result = self._optimize(model, bounds, fixed_features={0: 0.4})
        self.assertAllClose(
            result.criterion_candidates[:, 0],
            torch.tensor([0.4, 0.4, 0.4], device=self.device, dtype=torch.double),
            atol=1e-6,
            rtol=0,
        )

    def test_optimizer_options_are_accepted_and_forwarded(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        starting_points = bounds.new_tensor([[[0.25, 0.25]], [[0.75, 0.75]]])
        for restarts, samples in ((2, 32), (1, 1)):
            with self.subTest(num_restarts=restarts, raw_samples=samples):

                def initial_conditions(num_restarts, raw_samples, **kwargs):
                    self.assertEqual(num_restarts, restarts)
                    self.assertEqual(raw_samples, samples)
                    return starting_points[:num_restarts]

                result = self._optimize(
                    model,
                    bounds,
                    num_restarts=restarts,
                    raw_samples=samples,
                    ic_generator=initial_conditions,
                    options={"maxiter": 0, "method": "SLSQP"},
                )
                self.assertIsInstance(result, ThreePointInfillResult)
                self.assertEqual(result.criterion_candidates.shape, torch.Size([3, 2]))
                self.assertEqual(result.criterion_values.shape, torch.Size([3]))
                self.assertEqual(
                    sorted(b for row in result.criteria for b in row),
                    sorted(self.B_VALUES),
                )
                candidates = result.criterion_candidates
                self.assertTrue(
                    ((bounds[0] <= candidates) & (candidates <= bounds[1])).all()
                )
                matches = candidates[:, None, :] == starting_points[:restarts, 0, :]
                self.assertTrue(matches.all(dim=-1).any(dim=-1).all())

    def test_explicit_best_only_and_acq_values_true_are_accepted(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        result = self._optimize(
            model,
            bounds,
            return_best_only=True,
            return_acq_values=True,
        )
        self.assertIsInstance(result, ThreePointInfillResult)
        self.assertEqual(result.criterion_candidates.shape, torch.Size([3, 2]))
        self.assertEqual(result.criterion_values.shape, torch.Size([3]))
        candidates = result.criterion_candidates
        self.assertTrue(((bounds[0] <= candidates) & (candidates <= bounds[1])).all())

    @staticmethod
    def _fail_if_optimized(*args, **kwargs):
        raise AssertionError("optimization started before the guard")

    def test_return_best_only_false_raises(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        with self.assertRaises(ValueError):
            self._optimize(
                model,
                bounds,
                return_best_only=False,
                ic_generator=self._fail_if_optimized,
            )

    def test_return_acq_values_false_raises(self):
        model = self._make_model(torch.double)
        bounds = self._bounds(torch.double)
        with self.assertRaises(ValueError):
            self._optimize(
                model,
                bounds,
                return_acq_values=False,
                ic_generator=self._fail_if_optimized,
            )

#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import re
import warnings
from itertools import product
from unittest import mock

import torch
from botorch.acquisition import (
    LogExpectedImprovement,
    qExpectedImprovement,
    qKnowledgeGradient,
)
from botorch.exceptions.errors import OptimizationGradientError, UnsupportedError
from botorch.exceptions.warnings import OptimizationWarning
from botorch.fit import fit_gpytorch_mll
from botorch.generation.gen import (
    _get_scipy_optimizer_settings,
    gen_candidates_scipy,
    gen_candidates_torch,
    get_best_candidates,
)
from botorch.models import SingleTaskGP
from botorch.optim.batched_slsqp import fmin_slsqp_batched
from botorch.optim.parameter_constraints import evaluate_feasibility
from botorch.utils.testing import BotorchTestCase, MockAcquisitionFunction
from gpytorch import settings as gpt_settings
from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
from scipy.optimize import OptimizeResult


EPS = 1e-8

NOISE = [
    [0.127],
    [-0.113],
    [-0.345],
    [-0.034],
    [-0.069],
    [-0.272],
    [0.013],
    [0.056],
    [0.087],
    [-0.081],
]


class TestBaseCandidateGeneration(BotorchTestCase):
    def _setUp(self, double=False, expand=False):
        dtype = torch.double if double else torch.float
        train_x = torch.linspace(0, 1, 10, device=self.device, dtype=dtype).unsqueeze(
            -1
        )
        train_y = torch.sin(train_x * (2 * math.pi))
        noise = torch.tensor(NOISE, device=self.device, dtype=dtype)
        self.train_x = train_x
        self.train_y = train_y + noise
        if expand:
            self.train_x = self.train_x.expand(-1, 2)
            ics = torch.tensor([[0.5, 1.0]], device=self.device, dtype=dtype)
        else:
            ics = torch.tensor([[0.5]], device=self.device, dtype=dtype)
        self.initial_conditions = ics
        self.f_best = self.train_y.max().item()
        model = SingleTaskGP(self.train_x, self.train_y)
        self.model = model.to(device=self.device, dtype=dtype)
        self.mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        with warnings.catch_warnings():
            self.mll = fit_gpytorch_mll(
                self.mll, optimizer_kwargs={"options": {"maxiter": 1}}, max_attempts=1
            )


class TestGenCandidates(TestBaseCandidateGeneration):
    def test_gen_candidates_torch_broadcasted_bounds(self) -> None:
        ics = torch.rand(2, 1, 3, device=self.device)
        for lower in (0.0, torch.tensor(0.0), torch.zeros(1), torch.zeros(3)):
            if isinstance(lower, torch.Tensor):
                lower = lower.to(self.device)
            candidates, _ = gen_candidates_torch(
                initial_conditions=ics,
                acquisition_function=lambda X: -(X - 0.3).square().sum(dim=(-1, -2)),
                lower_bounds=lower,
                upper_bounds=1.0,
                fixed_features={0: 0.5},
                options={"maxiter": 2},
            )
            self.assertEqual(candidates.shape, ics.shape)
            self.assertTrue((candidates[..., 0] == 0.5).all())

    def test_gen_candidates(
        self,
        gen_candidates=gen_candidates_scipy,
        options=None,
        timeout_sec=None,
        **kwargs_for_gen_candidates,
    ):
        options = options or {}
        options = {**options, "maxiter": options.get("maxiter", 5)}
        for double in (True, False):
            self._setUp(double=double)
            acqfs = [
                qExpectedImprovement(self.model, best_f=self.f_best),
                qKnowledgeGradient(
                    self.model, num_fantasies=4, current_value=self.f_best
                ),
            ]
            for acqf in acqfs:
                ics = self.initial_conditions
                if isinstance(acqf, qKnowledgeGradient):
                    ics = ics.repeat(5, 1)

                kwargs = {
                    "initial_conditions": ics,
                    "acquisition_function": acqf,
                    "lower_bounds": 0,
                    "upper_bounds": 1,
                    "options": options or {},
                    "timeout_sec": timeout_sec,
                    **kwargs_for_gen_candidates,
                }
                if gen_candidates is gen_candidates_torch:
                    kwargs["callback"] = mock.MagicMock()
                candidates, _ = gen_candidates(**kwargs)

                if isinstance(acqf, qKnowledgeGradient):
                    candidates = acqf.extract_candidates(candidates)
                if gen_candidates is gen_candidates_torch:
                    self.assertTrue(kwargs["callback"].call_count > 0)

                self.assertTrue(-EPS <= candidates <= 1 + EPS)

    def test_gen_candidates_torch(self):
        self.test_gen_candidates(gen_candidates=gen_candidates_torch)

    def test_gen_candidates_scipy_custom_method_dispatch(self):
        """Smoke-test the scipy ``_custom`` callable-method path.

        Passing a callable via ``options["method"]`` should reach the user
        function via scipy's ``_custom`` dispatch. We confirm this minimally:
        a callable that raises a sentinel exception is passed in, and we
        assert the exception propagates back out of ``gen_candidates_scipy``.

        If any layer (gen.py extracts/forwards ``method``, minimize_with_timeout
        forwards ``method``, scipy dispatches to the callable) breaks the chain,
        this test catches it.
        """

        class _Reached(Exception):
            pass

        def custom_method(*args, **kwargs):
            raise _Reached

        self._setUp(double=True)
        acqf = qExpectedImprovement(self.model, best_f=self.f_best)
        with self.assertRaises(_Reached):
            gen_candidates_scipy(
                initial_conditions=self.initial_conditions,
                acquisition_function=acqf,
                lower_bounds=0,
                upper_bounds=1,
                options={"method": custom_method, "maxiter": 1},
            )

    def test_gen_candidates_with_fixed_features(
        self, gen_candidates=gen_candidates_scipy, options=None, timeout_sec=None
    ):
        options = options or {}
        options = {**options, "maxiter": 5}
        for double in (True, False):
            with self.subTest(double=double):
                self._setUp(double=double, expand=True)
                acqfs = [
                    qExpectedImprovement(self.model, best_f=self.f_best),
                    qKnowledgeGradient(
                        self.model, num_fantasies=4, current_value=self.f_best
                    ),
                    LogExpectedImprovement(self.model, best_f=self.f_best),
                ]
                for acqf in acqfs:
                    with self.subTest(acqf=type(acqf).__name__):
                        ics = self.initial_conditions
                        if isinstance(acqf, qKnowledgeGradient):
                            ics = ics.repeat(5, 1)

                        # Test with float fixed feature
                        with self.subTest(fixed_feature_type="float"):
                            candidates, _ = gen_candidates(
                                initial_conditions=ics,
                                acquisition_function=acqf,
                                lower_bounds=0,
                                upper_bounds=1,
                                fixed_features={1: 0.25},
                                options=options,
                                timeout_sec=timeout_sec,
                            )

                            self.assertEqual(
                                candidates.shape,
                                ics.shape,
                                msg=f"{candidates.shape} != {ics.shape}",
                            )

                            if isinstance(acqf, qKnowledgeGradient):
                                candidates = acqf.extract_candidates(candidates)
                            candidate = candidates.squeeze(0)
                            self.assertEqual(candidate.shape, (2,))
                            self.assertTrue(-EPS <= candidate[0] <= 1 + EPS)
                            self.assertTrue(candidate[1].item() == 0.25)

                        # Preparations for batched fixed features

                        if timeout_sec is not None:
                            options["max_optimization_problem_aggregation_size"] = 1

                        if not options.get("with_grad", True):
                            options["max_optimization_problem_aggregation_size"] = 1

                        # Test with tensor fixed features
                        with self.subTest(fixed_feature_type="tensor"):
                            batch_fixed_features = {
                                1: torch.tensor([0.25, 0.5, 0.75], device=self.device)
                            }
                            candidates, _ = gen_candidates(
                                initial_conditions=ics[None].repeat(3, 1, 1),
                                acquisition_function=acqf,
                                lower_bounds=0,
                                upper_bounds=1,
                                fixed_features=batch_fixed_features,
                                options=options,
                                timeout_sec=timeout_sec,
                            )

                            self.assertTrue(
                                candidates.shape == (3, *ics.shape),
                                msg=f"{candidates.shape} != {(3, *ics.shape)}",
                            )

                            if isinstance(acqf, qKnowledgeGradient):
                                candidates = acqf.extract_candidates(candidates)
                            candidates = candidates.squeeze(1)
                            self.assertTrue(
                                candidates.shape == (3, 2),
                                f"{candidates.shape} != {(3, 2)}",
                            )

                            self.assertTrue((-EPS <= candidates).all())
                            self.assertTrue((candidates <= 1 + EPS).all())
                            self.assertTrue(
                                (candidates[:, 1] == batch_fixed_features[1]).all()
                            )

    def test_gen_candidates_with_fixed_features_and_timeout(self):
        with self.assertLogs("botorch", level="INFO") as logs:
            self.test_gen_candidates_with_fixed_features(
                timeout_sec=1e-4,
                options={"disp": False},
            )
        self.assertTrue(any("Optimization timed out" in o for o in logs.output))

    def test_gen_candidates_torch_with_fixed_features(self):
        self.test_gen_candidates_with_fixed_features(
            gen_candidates=gen_candidates_torch
        )

    def test_gen_candidates_torch_with_fixed_features_and_timeout(self):
        with self.assertLogs("botorch", level="INFO") as logs:
            self.test_gen_candidates_with_fixed_features(
                gen_candidates=gen_candidates_torch,
                timeout_sec=1e-4,
            )
        self.assertTrue(any("Optimization timed out" in o for o in logs.output))

    def test_gen_candidates_torch_with_non_trailing_fixed_features(self):
        # The fixed features must be inserted at their positions, also if they are
        # not the last features, and must be removed from tensor-valued bounds.
        tkwargs = {"device": self.device, "dtype": torch.double}
        target = torch.tensor([0.2, 0.5, 0.7], **tkwargs)

        def acqf(X):
            return -(X - target).pow(2).sum(dim=(-1, -2))

        ics = torch.tensor([0.3, 0.4, 0.6], **tkwargs).expand(2, 1, 3)
        bounds = torch.tensor([[0.0] * 3, [1.0] * 3], **tkwargs)
        for fixed_features, (lower_bounds, upper_bounds) in product(
            ({0: 0.25}, {1: 0.25}, {2: 0.25}, {0: 0.25, 2: 0.75}),
            ((0.0, 1.0), (bounds[0], bounds[1])),
        ):
            candidates, acq_values = gen_candidates_torch(
                initial_conditions=ics,
                acquisition_function=acqf,
                lower_bounds=lower_bounds,
                upper_bounds=upper_bounds,
                fixed_features=fixed_features,
                options={"stopping_criterion_options": {"maxiter": 500}},
            )
            expected = target.clone()
            for i, value in fixed_features.items():
                expected[i] = value
            self.assertAllClose(candidates, expected.expand(2, 1, 3), atol=1e-2)
            self.assertAllClose(acq_values, acqf(candidates))

    def test_gen_candidates_scipy_with_fixed_features_inequality_constraints(self):
        options = {"maxiter": 5}
        for double in (True, False):
            self._setUp(double=double, expand=True)
            qEI = qExpectedImprovement(self.model, best_f=self.f_best)
            candidates, _ = gen_candidates_scipy(
                initial_conditions=self.initial_conditions.reshape(1, 1, -1),
                acquisition_function=qEI,
                inequality_constraints=[
                    (
                        torch.tensor([0], device=self.device),
                        torch.tensor([1], device=self.device),
                        0,
                    ),
                    (
                        torch.tensor([1], device=self.device),
                        torch.tensor([-1], device=self.device),
                        -1,
                    ),
                ],
                fixed_features={1: 0.25},
                options=options,
            )
            # candidates is of dimension 1 x 1 x 2
            # so we are squeezing all the singleton dimensions
            candidates = candidates.squeeze()
            self.assertTrue(-EPS <= candidates[0] <= 1 + EPS)
            self.assertTrue(candidates[1].item() == 0.25)

    def test_gen_candidates_scipy_warns_opt_failure(self):
        with warnings.catch_warnings(record=True) as ws:
            self.test_gen_candidates(options={"maxls": 1})
        expected_msg = re.compile(
            # The message changed with scipy 1.15, hence the different matching here.
            "Optimization failed within `scipy.optimize.minimize` with status 2"
            " and message ABNORMAL(|_TERMINATION_IN_LNSRCH)."
        )
        expected_warning_raised = any(
            issubclass(w.category, OptimizationWarning)
            and expected_msg.search(str(w.message))
            for w in ws
        )
        self.assertTrue(expected_warning_raised)

    def test_gen_candidates_scipy_warns_infeasible_result(self):
        for dtype in (torch.float, torch.double):
            initial_conditions = torch.ones(1, 1, 1, device=self.device, dtype=dtype)

            def nonlinear_constraint(x):
                return 0.2 - x.squeeze(-1)

            result = OptimizeResult(
                x=torch.full_like(initial_conditions, 0.6).cpu().numpy(),
                success=False,
                status=9,
                message="Iteration limit reached",
            )
            with (
                mock.patch(
                    "botorch.generation.gen.minimize_with_timeout",
                    return_value=result,
                ),
                self.assertWarnsRegex(
                    OptimizationWarning,
                    "The optimizer produced infeasible candidates.",
                ),
            ):
                candidates, _ = gen_candidates_scipy(
                    initial_conditions=initial_conditions,
                    acquisition_function=MockAcquisitionFunction(),
                    lower_bounds=0,
                    upper_bounds=1,
                    nonlinear_inequality_constraints=[(nonlinear_constraint, True)],
                    options={"maxiter": 1},
                    use_parallel_mode=False,
                )
            self.assertAllClose(candidates, torch.full_like(candidates, 0.6))

    def test_gen_candidates_scipy_maxiter_behavior(self):
        # Check that no warnings are raised & log produced on hitting maxiter.
        for method in ("SLSQP", "L-BFGS-B"):
            with (
                warnings.catch_warnings(record=True) as ws,
                self.assertLogs("botorch", level="INFO") as logs,
            ):
                self.test_gen_candidates(options={"maxiter": 1, "method": method})
            self.assertFalse(
                any(issubclass(w.category, OptimizationWarning) for w in ws)
            )
            self.assertTrue("iteration limit" in logs.output[-1])
        # Check that we handle maxfun as well.
        with (
            warnings.catch_warnings(record=True) as ws,
            self.assertLogs("botorch", level="INFO") as logs,
        ):
            self.test_gen_candidates(
                options={"maxiter": 100, "maxfun": 1, "method": "L-BFGS-B"}
            )
        self.assertFalse(any(issubclass(w.category, OptimizationWarning) for w in ws))
        self.assertTrue("function evaluation limit" in logs.output[-1])

    def test_gen_candidates_scipy_timeout_behavior(self):
        # Check that no warnings are raised & log produced on hitting timeout.
        for method in ("SLSQP", "L-BFGS-B"):
            with (
                warnings.catch_warnings(record=True) as ws,
                self.assertLogs("botorch", level="INFO") as logs,
            ):
                self.test_gen_candidates(options={"method": method}, timeout_sec=0.001)
            self.assertFalse(
                any(issubclass(w.category, OptimizationWarning) for w in ws)
            )
            self.assertTrue("Optimization timed out" in logs.output[-1])

    def test_gen_candidates_throws_error_when_forcing_parallel_and_timeout(self):
        # Check that no warnings are raised & log produced on hitting timeout.
        with self.assertRaisesRegex(NotImplementedError, "Not using"):
            self.test_gen_candidates(
                options={"method": "L-BFGS-B"},
                timeout_sec=0.001,
                use_parallel_mode=True,
            )

    def test_gen_candidates_torch_timeout_behavior(self):
        # Check that no warnings are raised & log produced on hitting timeout.
        with (
            warnings.catch_warnings(record=True) as ws,
            self.assertLogs("botorch", level="INFO") as logs,
        ):
            self.test_gen_candidates(
                gen_candidates=gen_candidates_torch, timeout_sec=0.001
            )
        self.assertFalse(any(issubclass(w.category, OptimizationWarning) for w in ws))
        self.assertTrue("Optimization timed out" in logs.output[-1])

    def test_gen_candidates_torch_optimizer_with_optimizer_args(self):
        """Test that optimizer is created with correct args."""
        self._setUp(double=False)
        qEI = qExpectedImprovement(self.model, best_f=self.f_best)

        # Test new structured API
        with self.subTest(api="structured"):
            # Create a mock optimizer class
            mock_optimizer_class = mock.MagicMock()
            mock_optimizer_instance = mock.MagicMock()
            mock_optimizer_class.return_value = mock_optimizer_instance

            gen_candidates_torch(
                initial_conditions=self.initial_conditions,
                acquisition_function=qEI,
                lower_bounds=0,
                upper_bounds=1,
                optimizer=mock_optimizer_class,
                options={
                    "optimizer_options": {"lr": 0.02, "weight_decay": 1e-5},
                    "stopping_criterion_options": {"maxiter": 1},
                },
            )

            # Verify that the optimizer was called with the correct arguments
            mock_optimizer_class.assert_called_once()
            call_args = mock_optimizer_class.call_args
            self.assertIn("params", call_args.kwargs)
            self.assertEqual(call_args.kwargs["lr"], 0.02)
            self.assertEqual(call_args.kwargs["weight_decay"], 1e-5)

        # Test backward compatibility with old maxiter parameter
        with self.subTest(api="backward_compat"):
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always", category=DeprecationWarning)
                gen_candidates_torch(
                    initial_conditions=self.initial_conditions,
                    acquisition_function=qEI,
                    lower_bounds=0,
                    upper_bounds=1,
                    options={"maxiter": 1},
                )
            # Verify deprecation warning was raised
            deprecation_warnings = [
                w for w in ws if issubclass(w.category, DeprecationWarning)
            ]
            self.assertTrue(len(deprecation_warnings) > 0)
            self.assertIn("maxiter", str(deprecation_warnings[0].message))

    def test_gen_candidates_scipy_warns_opt_no_res(self):
        ckwargs = {"dtype": torch.float, "device": self.device}

        test_ics = torch.rand(3, 1, **ckwargs)
        expected_msg = (
            "Optimization failed within `scipy.optimize.minimize` with no "
            "status returned to `res.`"
        )
        with (
            mock.patch("botorch.generation.gen.minimize_with_timeout") as mock_minimize,
            warnings.catch_warnings(record=True) as ws,
        ):
            mock_minimize.return_value = OptimizeResult(x=test_ics.cpu().numpy())

            gen_candidates_scipy(
                initial_conditions=test_ics,
                acquisition_function=MockAcquisitionFunction(),
                timeout_sec=1.0,
            )
        mock_minimize.assert_called()
        expected_warning_raised = any(
            issubclass(w.category, OptimizationWarning)
            and expected_msg in str(w.message)
            for w in ws
        )
        self.assertTrue(expected_warning_raised)

    def test_gen_candidates_scipy_nan_handling(self):
        for dtype, expected_regex in [
            (torch.float, "Consider using"),
            (torch.double, "gradient array"),
        ]:
            ckwargs = {"dtype": dtype, "device": self.device}

            test_ics = torch.rand(3, 1, **ckwargs)
            test_grad = torch.tensor([0.5, 0.2, float("nan")], **ckwargs)
            # test NaN in grad
            with mock.patch("torch.autograd.grad", return_value=[test_grad]):
                with self.assertRaisesRegex(OptimizationGradientError, expected_regex):
                    gen_candidates_scipy(
                        initial_conditions=test_ics,
                        acquisition_function=mock.Mock(return_value=test_ics),
                    )

            # test NaN in ``x``
            test_ics = torch.tensor([[0.0, 0.0, float("nan")]], **ckwargs)
            with self.assertRaisesRegex(RuntimeError, "array `x` are NaN."):
                gen_candidates_scipy(
                    initial_conditions=test_ics,
                    acquisition_function=mock.Mock(),
                )

    def test_gen_candidates_without_grad(self) -> None:
        """Test with ``with_grad=False`` (not supported for gen_candidates_torch)."""

        self.test_gen_candidates(
            gen_candidates=gen_candidates_scipy,
            options={"disp": False, "with_grad": False},
        )

        self.test_gen_candidates_with_fixed_features(
            gen_candidates=gen_candidates_scipy,
            options={"disp": False, "with_grad": False},
        )

    def test_gen_candidates_scipy_invalid_method(self) -> None:
        """Test with method that doesn't support constraint / bounds."""
        self._setUp(double=True, expand=True)
        acqf = qExpectedImprovement(self.model, best_f=self.f_best)
        with self.assertRaisesRegex(
            RuntimeWarning,
            "Method L-BFGS-B cannot handle constraints",
        ):
            gen_candidates_scipy(
                initial_conditions=self.initial_conditions,
                acquisition_function=acqf,
                options={"method": "L-BFGS-B"},
                inequality_constraints=[
                    (torch.tensor([0]), torch.tensor([1]), 0),
                    (torch.tensor([1]), torch.tensor([-1]), -1),
                ],
            )
        with self.assertRaisesRegex(
            RuntimeWarning,
            "Method Newton-CG cannot handle bounds",
        ):
            gen_candidates_scipy(
                initial_conditions=self.initial_conditions,
                acquisition_function=acqf,
                options={"method": "Newton-CG"},
                lower_bounds=0,
                upper_bounds=1,
            )

    def test_parallel_optimization_unsupported_error(self):
        self._setUp(double=True, expand=True)
        acqf = qExpectedImprovement(self.model, best_f=self.f_best)
        initial_conditions = torch.rand(3, 2, 2, 4, device=self.device)
        with self.assertRaisesRegex(
            UnsupportedError, "Initial conditions must have either 2 or 3 dimensions."
        ):
            gen_candidates_scipy(
                initial_conditions=initial_conditions,
                acquisition_function=acqf,
                use_parallel_mode=True,
            )

    def test_gen_candidates_scipy_errors_on_batch_shaped_fixed_features(self):
        self._setUp(double=False, expand=True)
        qEI = qExpectedImprovement(self.model, best_f=self.f_best)
        batch_fixed_features = {1: torch.tensor([[0.25], [1.0]], device=self.device)}
        with self.assertRaisesRegex(
            UnsupportedError,
            "Batch shaped fixed features are not supported",
        ):
            gen_candidates_scipy(
                initial_conditions=self.initial_conditions[None].repeat(2, 1, 1),
                acquisition_function=qEI,
                lower_bounds=0,
                upper_bounds=1,
                fixed_features=batch_fixed_features,
                use_parallel_mode=False,
                options={"max_optimization_problem_aggregation_size": 2},
            )


class _NegSquaredDistance(torch.nn.Module):
    """An acquisition function with a known maximizer, independent across batches."""

    def __init__(self, target: torch.Tensor):
        super().__init__()
        self.target = target

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return -((X - self.target) ** 2).sum(dim=(-1, -2))


class TestBatchedSLSQP(BotorchTestCase):
    def setUp(self):
        super().setUp()
        self.tkwargs = {"device": self.device, "dtype": torch.double}
        self.q, self.d, self.b = 2, 3, 5
        self.target = torch.tensor([[1.0, 1.0, 1.0], [0.5, 0.0, 0.2]], **self.tkwargs)
        self.acqf = _NegSquaredDistance(self.target)
        with torch.random.fork_rng():
            torch.manual_seed(0)
            self.ics = 0.4 * torch.rand(self.b, self.q, self.d, **self.tkwargs)

    def _gen(self, ics=None, **kwargs):
        kwargs.setdefault("lower_bounds", 0.0)
        kwargs.setdefault("upper_bounds", 2.0)
        return gen_candidates_scipy(
            initial_conditions=self.ics if ics is None else ics,
            acquisition_function=self.acqf,
            **kwargs,
        )

    def _assert_matches_independent_stacked_runs(self, **kwargs):
        """The batched path has to give the result of solving each restart alone."""
        with mock.patch(
            "botorch.generation.gen.fmin_slsqp_batched",
            wraps=fmin_slsqp_batched,
        ) as mock_batched:
            cands, values = self._gen(**kwargs)
        mock_batched.assert_called_once()
        self.assertEqual(cands.shape, self.ics.shape)
        for i in range(self.b):
            expected, expected_value = self._gen(
                ics=self.ics[i : i + 1], use_parallel_mode=False, **kwargs
            )
            self.assertAllClose(cands[i : i + 1], expected, atol=1e-4)
            self.assertAllClose(values[i], expected_value[0], atol=1e-6)
        return cands

    def test_linear_constraints(self):
        # x[:, 0] + x[:, 1] <= 1, and x[0, 2] == x[1, 2]
        cands = self._assert_matches_independent_stacked_runs(
            inequality_constraints=[
                (torch.tensor([0, 1]), -torch.ones(2, **self.tkwargs), -1.0)
            ],
            equality_constraints=[
                (torch.tensor([[0, 2], [1, 2]]), torch.tensor([1.0, -1.0]), 0.0)
            ],
        )
        self.assertTrue((cands[..., 0] + cands[..., 1] <= 1 + 1e-6).all())
        self.assertAllClose(cands[:, 0, 2], cands[:, 1, 2], atol=1e-6)

    def test_broadcastable_bounds(self):
        lower = torch.tensor(0.0, **self.tkwargs)
        upper = torch.tensor([[0.7, 1.5, 1.5], [1.5, 1.5, 0.15]], **self.tkwargs)
        ics = torch.minimum(self.ics, upper)
        constraints = [(torch.tensor([0]), torch.ones(1, **self.tkwargs), 0.0)]
        for fixed_features in (None, {1: 0.3}):
            with self.subTest(fixed_features=fixed_features):
                candidates, _ = self._gen(
                    ics=ics,
                    lower_bounds=lower,
                    upper_bounds=upper,
                    inequality_constraints=constraints,
                    fixed_features=fixed_features,
                    options={
                        "ftol": 1e-12,
                        "max_optimization_problem_aggregation_size": 1,
                    },
                    use_parallel_mode=True,
                )
                expected = torch.minimum(self.target, upper).expand_as(ics).clone()
                if fixed_features:
                    expected[..., 1] = 0.3
                self.assertAllClose(candidates, expected, atol=1e-6)

    def test_restart_specific_bounds_use_scipy(self):
        upper = torch.full_like(self.ics, 1.5)
        upper[0, 0, 0] = 0.7
        constraints = [(torch.tensor([0]), torch.ones(1, **self.tkwargs), 0.0)]
        with mock.patch("botorch.generation.gen.fmin_slsqp_batched") as mock_batched:
            candidates, _ = self._gen(
                upper_bounds=upper,
                inequality_constraints=constraints,
                options={"ftol": 1e-12},
            )
        mock_batched.assert_not_called()
        self.assertAllClose(candidates, torch.minimum(self.target, upper), atol=1e-6)
        with self.assertRaisesRegex(
            NotImplementedError, "need shared bounds across restarts"
        ):
            self._gen(
                upper_bounds=upper,
                inequality_constraints=constraints,
                use_parallel_mode=True,
            )

    def test_nonlinear_constraints(self):
        def intra(x):  # a point has to be in the ball around 0
            return 1.5 - (x**2).sum(dim=-1)

        def inter(x):  # first point may not be much larger than second
            return x[1, 0] + 0.2 - x[0, 0]

        nonlinear_inequality_constraints = [(intra, True), (inter, False)]
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always", category=OptimizationWarning)
            cands = self._assert_matches_independent_stacked_runs(
                nonlinear_inequality_constraints=nonlinear_inequality_constraints,
                # the unconstrained optimum is infeasible, so the constraints are
                # active at the solution
                lower_bounds=-2.0,
                options={"ftol": 1e-12},
            )
        # in particular, no infeasible candidates are reported
        self.assertFalse(any(issubclass(w.category, OptimizationWarning) for w in ws))
        self.assertTrue(
            evaluate_feasibility(
                X=cands,
                nonlinear_inequality_constraints=nonlinear_inequality_constraints,
            ).all()
        )

    def test_fixed_features(self):
        fixed_features = {1: 0.3}
        cands = self._assert_matches_independent_stacked_runs(
            fixed_features=fixed_features,
            inequality_constraints=[
                (torch.tensor([0, 2]), -torch.ones(2, **self.tkwargs), -1.0)
            ],
            nonlinear_inequality_constraints=[
                (lambda x: 1.2 - x[..., 0] ** 2 - x[..., 1] ** 2 - x[..., 2], True)
            ],
        )
        self.assertTrue((cands[..., 1] == 0.3).all())
        self.assertTrue((cands[..., 0] + cands[..., 2] <= 1 + 1e-6).all())
        # tensor valued fixed features without a batch dimension are fine
        self._gen(
            fixed_features={1: torch.tensor(0.3, **self.tkwargs)},
            inequality_constraints=[
                (torch.tensor([0, 2]), -torch.ones(2, **self.tkwargs), -1.0)
            ],
        )

    def test_batch_shaped_fixed_features(self):
        # Fixed features with different values per restart, on a feature that is
        # not part of the constraints.
        fixed_values = torch.linspace(0.1, 0.9, self.b, **self.tkwargs)
        ineq = [(torch.tensor([0, 2]), -torch.ones(2, **self.tkwargs), -1.0)]
        with mock.patch(
            "botorch.generation.gen.fmin_slsqp_batched", wraps=fmin_slsqp_batched
        ) as mock_batched:
            cands, values = self._gen(
                fixed_features={1: fixed_values}, inequality_constraints=ineq
            )
        mock_batched.assert_called_once()
        self.assertAllClose(cands[..., 1], fixed_values.unsqueeze(-1).expand(-1, 2))
        for i in range(self.b):
            expected, expected_value = self._gen(
                ics=self.ics[i : i + 1],
                fixed_features={1: fixed_values[i].item()},
                inequality_constraints=ineq,
                use_parallel_mode=False,
            )
            self.assertAllClose(cands[i : i + 1], expected, atol=1e-6)
            self.assertAllClose(values[i], expected_value[0], atol=1e-8)

    def test_dispatch(self):
        ineq = [(torch.tensor([0, 1]), -torch.ones(2, **self.tkwargs), -1.0)]
        with mock.patch(
            "botorch.generation.gen.fmin_slsqp_batched", wraps=fmin_slsqp_batched
        ) as mock_batched:
            self._gen(inequality_constraints=ineq)
            self.assertEqual(mock_batched.call_count, 1)
            # not for a different method, or if switched off
            self._gen(inequality_constraints=ineq, use_parallel_mode=False)
            self._gen()
            self._gen(options={"method": "L-BFGS-B"})
            self.assertEqual(mock_batched.call_count, 1)

        with self.assertRaisesRegex(NotImplementedError, "timeout_sec"):
            self._gen(
                inequality_constraints=ineq, use_parallel_mode=True, timeout_sec=10.0
            )

    def test_get_scipy_optimizer_settings(self):
        ineq = [(torch.tensor([1, 2]), torch.ones(2), 1.0)]
        inter_point_eq = [(torch.tensor([[0, 1], [1, 2]]), torch.ones(2), 1.0)]
        nonlin = [(lambda x: x.sum(), True)]

        def can_use(options=None, **kwargs):
            """Whether ``gen_candidates_scipy`` would use batched SLSQP."""
            kwargs = {
                "timeout_sec": None,
                "fixed_features": None,
                "inequality_constraints": ineq,
                "equality_constraints": None,
                "nonlinear_inequality_constraints": None,
                **kwargs,
            }
            method, _, why_not_fast_path = _get_scipy_optimizer_settings(
                options=options or {}, **kwargs
            )
            return method == "SLSQP" and not why_not_fast_path

        self.assertTrue(can_use())
        self.assertTrue(can_use(options={"maxiter": 5, "ftol": 1e-3}))
        # ``tol`` is an alias for ``ftol``
        self.assertTrue(can_use(options={"tol": 1e-8}))
        self.assertTrue(
            can_use(
                options={"method": "SLSQP"},
                fixed_features={0: 1.0, 1: torch.tensor(2.0)},
            )
        )
        self.assertTrue(can_use(nonlinear_inequality_constraints=nonlin))
        # SLSQP is only the default with constraints
        self.assertFalse(can_use(inequality_constraints=None))
        self.assertTrue(
            can_use(inequality_constraints=None, options={"method": "SLSQP"})
        )
        self.assertFalse(can_use(options={"method": "L-BFGS-B"}))
        self.assertFalse(can_use(timeout_sec=1.0))
        self.assertFalse(can_use(options={"maxfun": 5}))
        self.assertFalse(can_use(options={"with_grad": False}))
        # batch shaped fixed features are fine, as long as they do not enter the
        # constraints
        batch_ff = {0: torch.ones(2)}
        self.assertTrue(
            can_use(fixed_features=batch_ff, equality_constraints=inter_point_eq)
        )
        for kwargs in (
            {"inequality_constraints": ineq},
            {"equality_constraints": inter_point_eq},
            {"nonlinear_inequality_constraints": nonlin},
        ):
            self.assertFalse(
                can_use(
                    fixed_features={1: torch.ones(2)},
                    **{"inequality_constraints": None, **kwargs},
                )
            )

    def test_callback_and_failures(self):
        ineq = [(torch.tensor([0, 1]), -torch.ones(2, **self.tkwargs), -1.0)]
        callback = mock.Mock()
        self._gen(inequality_constraints=ineq, options={"callback": callback})
        self.assertGreater(callback.call_count, 0)

        # an unreachable iteration limit is logged, not warned about
        with (
            warnings.catch_warnings(record=True) as ws,
            self.assertLogs("botorch", level="INFO") as logs,
        ):
            warnings.simplefilter("always")
            self._gen(inequality_constraints=ineq, options={"maxiter": 1})
        self.assertFalse(any(issubclass(w.category, OptimizationWarning) for w in ws))
        self.assertTrue(any("iteration limit" in out for out in logs.output))

    def test_infeasible_result_warning(self):
        # contradicting constraints x_0 >= 1.5 and x_0 <= 0.5
        with self.assertWarnsRegex(OptimizationWarning, "Optimization failed"):
            self._gen(
                inequality_constraints=[
                    (torch.tensor([0]), torch.ones(1, **self.tkwargs), 1.5),
                    (torch.tensor([0]), -torch.ones(1, **self.tkwargs), -0.5),
                ],
            )


class TestRandomRestartOptimization(TestBaseCandidateGeneration):
    def test_random_restart_optimization(self):
        for double in (True, False):
            self._setUp(double=double)
            with gpt_settings.debug(False):
                best_f = self.model(self.train_x).mean.max().item()
            qEI = qExpectedImprovement(self.model, best_f=best_f)
            bounds = torch.tensor([[0.0], [1.0]]).type_as(self.train_x)
            batch_ics = torch.rand(2, 1).type_as(self.train_x)
            batch_candidates, batch_acq_values = gen_candidates_scipy(
                initial_conditions=batch_ics,
                acquisition_function=qEI,
                lower_bounds=bounds[0],
                upper_bounds=bounds[1],
                options={"maxiter": 3},
            )
            candidates = get_best_candidates(
                batch_candidates=batch_candidates, batch_values=batch_acq_values
            )
            self.assertTrue(-EPS <= candidates <= 1 + EPS)

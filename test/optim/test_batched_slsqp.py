#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import io
from contextlib import redirect_stdout

import numpy as np
from botorch.optim.batched_slsqp import _minimize_slsqp_batched, fmin_slsqp_batched
from botorch.utils.testing import BotorchTestCase
from scipy.optimize import minimize


class TestBatchedSLSQP(BotorchTestCase):
    @staticmethod
    def quadratic_toy_func(x, batch_indices=None):
        f = np.sum(x**2, axis=-1)
        g = 2 * x
        if batch_indices is not None:
            # Just to verify batch_indices is passed correctly
            assert isinstance(batch_indices, list)
            assert len(batch_indices) == len(x)
        return f, g

    @staticmethod
    def sum_constraint(x):
        # x_0 + x_1 >= 1, for each row
        k, n = x.shape
        jac = np.zeros((k, 1, n))
        jac[:, 0, :2] = 1.0
        return x[:, :2].sum(-1, keepdims=True) - 1.0, jac

    def test_basic_optimization(self):
        """Test basic optimization functionality."""
        func = self.quadratic_toy_func
        x0 = np.array([[1.0], [2.0], [3.0]])

        xs, fs, results = fmin_slsqp_batched(func, x0)

        self.assertEqual(xs.shape, (3, 1))
        self.assertEqual(fs.shape, (3,))
        self.assertEqual(len(results), 3)
        # All solutions should be close to 0
        self.assertTrue(np.allclose(xs, 0.0, atol=1e-5))
        self.assertTrue(np.allclose(fs, 0.0, atol=1e-5))
        # Check that all optimizations were successful
        for result in results:
            self.assertTrue(result["success"])
            self.assertEqual(result["status"], 0)
            # no constraints, no multipliers
            self.assertEqual(len(result["multipliers"]), 0)

    def test_with_bounds(self):
        """Test optimization with bounds."""

        # Simple quadratic function: f(x) = (x - 2)^2
        def func(x):
            f = np.sum((x - 2) ** 2, axis=1)
            g = 2 * (x - 2)
            return f, g

        x0 = np.array([[-1.0], [0.0], [1.0]])
        for bounds, expected in (
            ([(0, 1)], 1.0),
            ([(None, 1)], 1.0),
            ([(-np.inf, 1)], 1.0),
            ([(0, None)], 2.0),
        ):
            with self.subTest(bounds=bounds):
                xs, fs, results = fmin_slsqp_batched(func, x0, bounds=bounds)
                self.assertTrue(np.allclose(xs, expected, atol=1e-5))
                for result in results:
                    self.assertTrue(result["success"])

    def test_multidimensional(self):
        """Test optimization with multidimensional input."""

        # f(x) = sum((x - [1, 2, 3])^2)
        def func(x):
            target = np.array([1.0, 2.0, 3.0])
            return np.sum((x - target) ** 2, axis=1), 2 * (x - target)

        x0 = np.arange(1, 13, dtype=float).reshape(4, 3)
        xs, fs, results = fmin_slsqp_batched(func, x0)

        self.assertEqual(xs.shape, (4, 3))
        self.assertEqual(fs.shape, (4,))
        self.assertTrue(np.allclose(xs, [1.0, 2.0, 3.0], atol=1e-5))
        self.assertTrue(np.allclose(fs, 0.0, atol=1e-5))

    def test_pass_batch_indices(self):
        """Test that batch_indices index into the original batch."""
        indices = []

        def func(x, batch_indices):
            indices.append(batch_indices)
            # each row has a different optimum, so the rows finish at different
            # times and the batch shrinks
            target = np.array(batch_indices, dtype=float)[:, None]
            return np.sum((x - target) ** 2, axis=1), 2 * (x - target)

        x0 = np.array([[5.0], [5.0], [5.0]])
        xs, _, _ = fmin_slsqp_batched(func, x0, pass_batch_indices=True)

        self.assertTrue(np.allclose(xs, [[0.0], [1.0], [2.0]], atol=1e-5))
        self.assertEqual(indices[0], [0, 1, 2])
        for ind in indices:
            self.assertIsInstance(ind, list)
            self.assertEqual(ind, sorted(set(ind)))
            self.assertTrue(set(ind) <= {0, 1, 2})

    def test_callback(self):
        """Test optimization with callback function."""
        func = self.quadratic_toy_func
        iterations = [0]

        def callback(_):
            # _ is a single point, not a batch
            iterations[0] += 1
            return False  # Don't stop optimization

        x0 = np.array([[1.0], [2.0], [3.0]])
        xs, fs, results = fmin_slsqp_batched(func, x0, callback=callback)

        self.assertTrue(np.allclose(xs, 0.0, atol=1e-5))
        self.assertTrue(np.allclose(fs, 0.0, atol=1e-5))
        # The callback is called once per iteration of each row.
        self.assertEqual(iterations[0], sum(r["nit"] for r in results))

        with self.subTest("Halting after one step"):

            def one_step_callback(_):
                raise StopIteration

            xs_one_step, fs_one_step, results_one_step = fmin_slsqp_batched(
                func, x0, callback=one_step_callback
            )
            self.assertEqual(xs_one_step.shape, (3, 1))
            self.assertEqual(fs_one_step.shape, (3,))
            for result in results_one_step:
                self.assertFalse(result["success"])
                self.assertEqual(result["nit"], 1)
                # as in scipy, the core's mode is returned after a halt
                self.assertIn(result["status"], (-1, 1))

        with self.subTest("Halting a single row"):
            # The optimum of the first row is negative, the ones of the others are
            # positive, so only the first row is halted (when it gets negative).
            targets = np.array([[-5.0, -5.0], [1.0, 1.0], [2.0, 2.0]])
            weights = np.array([1.0, 10.0])  # takes some iterations

            def func_rows(x, batch_indices):
                diff = x - targets[batch_indices]
                return np.sum(weights * diff**2, axis=1), 2 * weights * diff

            def halt_first_row(intermediate_result):
                if (intermediate_result.x < 0).any():
                    raise StopIteration

            x0_2d = np.full((3, 2), 0.1)
            _, _, results_halted = fmin_slsqp_batched(
                func_rows, x0_2d, callback=halt_first_row, pass_batch_indices=True
            )
            _, _, results_full = fmin_slsqp_batched(
                func_rows, x0_2d, pass_batch_indices=True
            )
            self.assertFalse(results_halted[0]["success"])
            self.assertLess(results_halted[0]["nit"], results_full[0]["nit"])
            # the other rows are not affected by the halt of the first one
            for res_halted, res_full in zip(results_halted[1:], results_full[1:]):
                self.assertTrue(res_halted["success"])
                self.assertEqual(res_halted["nit"], res_full["nit"])
                self.assertTrue(np.array_equal(res_halted["x"], res_full["x"]))

    def test_maxiter(self):
        """Test the maxiter parameter."""

        # an ill-conditioned quadratic that takes more than one iteration
        def func(x):
            w = np.array([1.0, 100.0])
            return np.sum(w * x**2, axis=1), 2 * w * x

        x0 = np.array([[10.0, 3.0], [20.0, 1.0], [30.0, 2.0]])
        xs, fs, results = fmin_slsqp_batched(
            func,
            x0,
            constraints=[{"type": "ineq", "fun": self.sum_constraint}],
            maxiter=1,
        )

        self.assertEqual(xs.shape, (3, 2))
        self.assertEqual(len(results), 3)
        # Check that all optimizations were stopped due to maxiter
        for result in results:
            self.assertFalse(result["success"])
            self.assertEqual(result["status"], 9)
            self.assertEqual(result["message"], "Iteration limit reached")
            self.assertEqual(result["nit"], 1)

    def test_ftol(self):
        """Test the ftol parameter."""
        func = self.quadratic_toy_func
        x0 = np.array([[1.0], [2.0], [3.0]])

        # Run optimization with very strict ftol
        xs, fs, _ = fmin_slsqp_batched(func, x0, ftol=1e-15)

        self.assertTrue(np.allclose(xs, 0.0, atol=1e-7))
        self.assertTrue(np.allclose(fs, 0.0, atol=1e-14))

    def test_tol(self):
        """Test that ``tol`` is an alias for ``ftol``, which takes precedence."""
        func = self.quadratic_toy_func
        x0 = np.array([[1.0, 3.0], [2.0, -1.0]])
        constraints = [{"type": "ineq", "fun": self.sum_constraint}]
        _, _, results_ftol = fmin_slsqp_batched(
            func, x0, constraints=constraints, ftol=1e-12
        )
        _, _, results_tol = fmin_slsqp_batched(
            func, x0, constraints=constraints, tol=1e-12
        )
        _, _, results_both = fmin_slsqp_batched(
            func, x0, constraints=constraints, ftol=1e-12, tol=1.0
        )
        _, _, results_default = fmin_slsqp_batched(func, x0, constraints=constraints)
        _, _, results_loose = fmin_slsqp_batched(
            func, x0, constraints=constraints, ftol=1e-6
        )
        for res_ftol, res_tol, res_both, res_default, res_loose in zip(
            results_ftol, results_tol, results_both, results_default, results_loose
        ):
            self.assertTrue(np.array_equal(res_ftol["x"], res_tol["x"]))
            self.assertTrue(np.array_equal(res_ftol["x"], res_both["x"]))
            self.assertTrue(np.array_equal(res_default["x"], res_loose["x"]))
        # ``tol`` is not ignored: a very loose tolerance stops the first row early
        _, _, results_tol_loose = fmin_slsqp_batched(
            func, x0, constraints=constraints, tol=1.0
        )
        self.assertLess(results_tol_loose[0]["nit"], results_tol[0]["nit"])

    def test_disp(self):
        """Test that ``disp`` prints a convergence message per row, only if True."""
        func = self.quadratic_toy_func
        x0 = np.array([[1.0], [2.0]])
        for disp, n_messages in ((False, 0), (True, 2)):
            with redirect_stdout(io.StringIO()) as out:
                fmin_slsqp_batched(func, x0, disp=disp)
            self.assertEqual(
                out.getvalue().count("Optimization terminated successfully"),
                n_messages,
            )

    def test_evaluation_counts(self):
        """Test that function values and gradients are computed together."""
        n_rows = []

        def func(x):
            n_rows.append(len(x))
            return self.quadratic_toy_func(x)

        x0 = np.array([[1.0, 2.0], [-3.0, 0.5]])
        _, _, results = fmin_slsqp_batched(
            func, x0, constraints=[{"type": "ineq", "fun": self.sum_constraint}]
        )
        for result in results:
            self.assertGreater(result["nfev"], 1)
            self.assertGreater(result["njev"], 1)
        # The core asks for the gradient at the point at which it evaluated the
        # function, this is answered from the cache, so ``func`` is evaluated
        # once per function evaluation of the core.
        self.assertEqual(sum(n_rows), sum(r["nfev"] for r in results))
        self.assertLess(sum(n_rows), sum(r["nfev"] + r["njev"] for r in results))

    def test_invalid_bounds_shape(self):
        """Test optimization with bounds of the wrong shape."""
        func = self.quadratic_toy_func
        x0 = np.array([[1.0], [2.0], [3.0]])
        # Incorrect shape for 1D input
        bounds = [(0, 1), (0, 1)]
        with self.assertRaisesRegex(ValueError, "length of x0 != length of bounds"):
            fmin_slsqp_batched(func, x0, bounds=bounds)

    def test_invalid_bounds_order(self):
        """Test optimization with bounds of the wrong order."""
        func = self.quadratic_toy_func
        x0 = np.array([[1.0], [2.0], [3.0]])
        # Lower bound is greater than upper bound
        bounds = [(1, 0)]
        with self.assertRaisesRegex(ValueError, "lower bounds is greater"):
            fmin_slsqp_batched(func, x0, bounds=bounds)

    def test_unknown_options(self):
        """Test that unknown options are reported, as in scipy."""
        with self.assertWarnsRegex(Warning, "Unknown solver options"):
            _minimize_slsqp_batched(
                self.quadratic_toy_func, np.array([[1.0]]), not_an_option=1
            )

    def test_matches_scipy_with_constraints(self):
        # Every row has to behave exactly like an independent call to scipy,
        # for linear and nonlinear, equality and inequality constraints.
        rng = np.random.default_rng(0)
        b, n = 5, 4
        targets = rng.uniform(-1, 2, (b, n))
        x0 = rng.uniform(0, 0.2, (b, n))
        x0[:, 1] = x0[:, 0]
        bounds = [(0, 1.5)] * n

        def func(x, batch_indices):
            t = targets[batch_indices]
            return ((x - t) ** 2).sum(1), 2 * (x - t)

        def lin(x):
            return 1 - x.sum(1, keepdims=True), np.full((len(x), 1, n), -1.0)

        def eq(x):
            jac = np.broadcast_to(np.array([[1.0, -1.0, 0, 0]]), (len(x), 1, n))
            return x[:, :1] - x[:, 1:2], jac

        def nonlin(x):
            return 2 - (x**2).sum(1, keepdims=True), -2 * x[:, None, :]

        constraints = [
            {"type": "ineq", "fun": nonlin},
            {"type": "ineq", "fun": lin},
            {"type": "eq", "fun": eq},
        ]
        xs, fs, results = fmin_slsqp_batched(
            func,
            x0,
            bounds=bounds,
            constraints=constraints,
            pass_batch_indices=True,
        )
        scipy_constraints = [
            {
                "type": "ineq",
                "fun": lambda x: 2 - (x**2).sum(),
                "jac": lambda x: -2 * x,
            },
            {
                "type": "ineq",
                "fun": lambda x: 1 - x.sum(),
                "jac": lambda x: -np.ones(n),
            },
            {
                "type": "eq",
                "fun": lambda x: x[0] - x[1],
                "jac": lambda x: np.array([1.0, -1.0, 0, 0]),
            },
        ]
        for i in range(b):
            ref = minimize(
                lambda x, i=i: ((x - targets[i]) ** 2).sum(),
                x0[i],
                jac=lambda x, i=i: 2 * (x - targets[i]),
                method="SLSQP",
                bounds=bounds,
                constraints=scipy_constraints,
            )
            self.assertAllClose(xs[i], ref.x, atol=1e-6)
            self.assertEqual(results[i]["nit"], ref.nit)
            self.assertEqual(results[i]["status"], ref.status)
            if "multipliers" in ref:  # scipy >= 1.16
                self.assertAllClose(results[i]["multipliers"], ref.multipliers)
            self.assertTrue(results[i]["success"])
            self.assertLessEqual(xs[i].sum(), 1 + 1e-6)
            self.assertAlmostEqual(xs[i, 0], xs[i, 1], places=6)

    def test_rows_are_independent(self):
        # Optimizing a row together with others gives the same result as alone.
        x0 = np.array([[0.9, 0.9], [0.1, 0.0], [3.0, -2.0]])
        constraints = [{"type": "ineq", "fun": self.sum_constraint}]
        xs, _, _ = fmin_slsqp_batched(
            self.quadratic_toy_func, x0, constraints=constraints
        )
        for i in range(len(x0)):
            xs_i, _, _ = fmin_slsqp_batched(
                self.quadratic_toy_func, x0[i : i + 1], constraints=constraints
            )
            self.assertAllClose(xs[i], xs_i[0], atol=1e-9)
        # The constrained optimum of min |x|^2 s.t. x_0 + x_1 >= 1.
        self.assertAllClose(xs, np.full((3, 2), 0.5), atol=1e-5)

    def test_infeasible_constraints_fail_per_row(self):
        # Contradicting constraints (x >= 1 and x <= 0) are not solvable, the
        # failure is reported for the row.
        def lower(x):
            return x - 1, np.ones((len(x), 1, 1))

        def upper(x):
            return -x, -np.ones((len(x), 1, 1))

        _, _, results = fmin_slsqp_batched(
            self.quadratic_toy_func,
            np.array([[0.5], [0.2]]),
            constraints=[
                {"type": "ineq", "fun": lower},
                {"type": "ineq", "fun": upper},
            ],
        )
        for result in results:
            self.assertFalse(result["success"])

#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""
Batched SLSQP: a lockstep driver around SciPy's reverse-communication SLSQP.

SciPy's SLSQP core does not evaluate anything itself. It returns with a ``mode``
asking for the function and constraint values (``mode == 1``) or for the gradient
and constraint normals (``mode == -1``) and is re-entered with the answer. All of
its state lives in explicit objects. Hence, ``b`` independent SLSQP solves can be
advanced in lockstep: step every live solve until it asks for an evaluation,
evaluate *all* requested points with one batched call (e.g. one batched
acquisition function call), and scatter the answers back. In contrast to summing
the restarts into one big problem, the solves stay fully independent (own BFGS
matrix, merit function, line search and stopping test).

This file explicitly supports all SciPy versions from 1.13 to 1.18. It might
break for higher versions, as it uses internal APIs. In SciPy 1.16 the core of
SLSQP was ported from FORTRAN to C, changing its interface (explicit state
dictionary instead of many scalar arguments, no augmented gradient / constraint
matrix); we handle both.
"""

# The optimization loop in ``_minimize_slsqp_batched`` and the workspace sizes in
# ``OptimState`` are derived from ``scipy.optimize._slsqp_py._minimize_slsqp``,
# which is licensed as follows.
#
# Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above
#    copyright notice, this list of conditions and the following
#    disclaimer in the documentation and/or other materials provided
#    with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal, TypedDict

import numpy as np
from botorch.optim.utils import check_scipy_version_at_least
from scipy.optimize._constraints import old_bound_to_new
from scipy.optimize._optimize import (
    _call_callback_maybe_halt,
    _check_unknown_options,
    _wrap_callback,
    OptimizeResult,
)

__all__ = ["BatchedConstraint", "fmin_slsqp_batched"]

uses_c_implementation = check_scipy_version_at_least(minor=16)

if uses_c_implementation:
    from scipy.optimize._slsqplib import slsqp

    try:
        from scipy.linalg.lapack import HAS_ILP64
    except ImportError:  # pragma: no cover
        HAS_ILP64 = False
else:  # pragma: no cover
    from scipy.optimize._slsqp import slsqp


# Same as in ``scipy.optimize._slsqp_py._minimize_slsqp``. A row whose
# optimization is halted by the callback ends with mode -1 or 1, as in SciPy.
exit_modes = {
    -1: "Gradient evaluation required (g & a)",
    0: "Optimization terminated successfully",
    1: "Function evaluation required (f & c)",
    2: "More equality constraints than independent variables",
    3: "More than 3*n iterations in LSQ subproblem",
    4: "Inequality constraints incompatible",
    5: "Singular matrix E in LSQ subproblem",
    6: "Singular matrix C in LSQ subproblem",
    7: "Rank-deficient equality constraint subproblem HFTI",
    8: "Positive directional derivative for linesearch",
    9: "Iteration limit reached",
}


class BatchedConstraint(TypedDict):
    r"""A constraint for ``fmin_slsqp_batched``, shared by all rows.

    ``fun`` maps an array of shape ``k x n`` (``k`` rows) to the tuple of the
    constraint values ``c`` of shape ``k x m_c`` and their Jacobians of shape
    ``k x m_c x n``. ``m_c`` has to be the same for all calls. As in SciPy,
    inequality constraints mean ``c >= 0`` and equality constraints ``c == 0``.
    """

    type: Literal["eq", "ineq"]
    fun: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


class OptimState:
    r"""All memory one SLSQP solve needs between re-entries into the core.

    Hides the differences between the FORTRAN (scipy < 1.16) and the C core.
    """

    def __init__(
        self,
        x0: np.ndarray,
        m: int,
        meq: int,
        maxiter: int,
        ftol: float,
        cache: tuple[float, np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        r"""Initialize the state of one SLSQP solve.

        Args:
            x0: The starting point of shape ``n``.
            m: The total number of constraints.
            meq: The number of equality constraints.
            maxiter: The maximum number of iterations.
            ftol: The precision target of the stopping criterion.
            cache: The function value, gradient, constraint values and constraint
                Jacobian at ``x0``, which are passed to the core in its first call.
        """
        n = len(x0)
        self.n, self.m, self.meq = n, m, meq
        self.x = np.array(x0, dtype=np.float64)
        self.fx = 0.0
        self.nfev = 0  # number of function values passed to the core
        self.njev = 0  # number of gradients passed to the core
        self.prev_iteration = 0
        self.done = False
        # f, g and the constraints are computed together, the last ones are
        # cached as the core usually asks for the gradient at the point at which
        # it just asked for the function value.
        self.cache_x = self.x.copy()
        self.cache = cache
        if uses_c_implementation:
            self.g = np.zeros(n)
            self.C = np.zeros([max(1, m), n], dtype=np.float64, order="F")
            self.d = np.zeros([max(1, m)], dtype=np.float64)
            self.mult = np.zeros([max(1, m + 2 * n + 2)], dtype=np.float64)
            buffer_size = (
                n * (n + 1) // 2
                + 3 * m * n
                - (m + 5 * n + 7) * meq
                + 9 * m
                + 8 * n * n
                + 35 * n
                + meq * meq
                + 28
            )
            if m == meq:  # no inequality constraints
                buffer_size += 2 * n * (n + 1)
            self.buffer = np.zeros(max(buffer_size, 1), dtype=np.float64)
            self.indices = np.zeros(
                [max(m + 2 * n + 2, 1)], dtype=np.int64 if HAS_ILP64 else np.int32
            )
            self.state_dict = {
                "acc": ftol,
                "alpha": 0.0,
                "f0": 0.0,
                "gs": 0.0,
                "h1": 0.0,
                "h2": 0.0,
                "h3": 0.0,
                "h4": 0.0,
                "t": 0.0,
                "t0": 0.0,
                "tol": 10.0 * ftol,
                "exact": 0,
                "inconsistent": 0,
                "reset": 0,
                "iter": 0,
                "itermax": int(maxiter),
                "line": 0,
                "m": m,
                "meq": meq,
                "mode": 0,
                "n": n,
            }
        else:  # pragma: no cover
            la = max(1, m)
            n1 = n + 1
            mineq = m - meq + n1 + n1
            len_w = (
                (3 * n1 + m) * (n1 + 1)
                + (n1 - meq + 1) * (mineq + 2)
                + 2 * mineq
                + (n1 + mineq) * (n1 - meq)
                + 2 * meq
                + n1
                + ((n + 1) * n) // 2
                + 2 * m
                + 3 * n
                + 3 * n1
                + 1
            )
            self.w = np.zeros(len_w)
            self.jw = np.zeros(mineq)
            # the FORTRAN core wants gradient and normals padded by one entry
            self.g = np.zeros(n + 1)
            self.a = np.zeros((la, n + 1), order="F")
            self.c = np.zeros(m)
            # scalar state variables are modified in-place by the core
            self.acc = np.array(ftol, float)
            self.majiter = np.array(maxiter - 1, int)
            self.mode_arr = np.array(0, int)
            self.scalars = [np.array(0, float) for _ in range(10)]  # alpha ... tol
            self.int_scalars = [np.array(0, int) for _ in range(8)]  # iexact ... n3
        # mode 0 on entry: the core needs f, g, c and the normals at x0
        f, g, c, J = cache
        self.set_values(f, c)
        self.set_gradients(g, J)

    def set_values(self, f: float, c: np.ndarray) -> None:
        r"""Answer a ``mode == 1`` request: function and constraint values.

        Args:
            f: The function value.
            c: The constraint values of shape ``m``.
        """
        self.nfev += 1
        self.fx = float(f)
        if self.m:
            if uses_c_implementation:
                self.d[: self.m] = c
            else:  # pragma: no cover
                self.c[:] = c

    def set_gradients(self, g: np.ndarray, J: np.ndarray) -> None:
        r"""Answer a ``mode == -1`` request: gradient and constraint normals.

        Args:
            g: The gradient of shape ``n``.
            J: The constraint Jacobian of shape ``m x n``.
        """
        self.njev += 1
        if uses_c_implementation:
            self.g[:] = g
            if self.m:
                self.C[: self.m, :] = J
        else:  # pragma: no cover
            self.g[: self.n] = g
            if self.m:
                self.a[: self.m, : self.n] = J

    def step(self, xl: np.ndarray, xu: np.ndarray) -> int:
        r"""Run the core until it needs an evaluation or is done.

        Args:
            xl: The lower bounds of shape ``n``, NaN where unbounded.
            xu: The upper bounds of shape ``n``, NaN where unbounded.

        Returns:
            The mode of the core: 1 if it needs the function and constraint values
            at ``self.x``, -1 if it needs the gradients, otherwise it is done.
        """
        if uses_c_implementation:
            slsqp(
                self.state_dict,
                self.fx,
                self.g,
                self.C,
                self.d,
                self.x,
                self.mult,
                xl,
                xu,
                self.buffer,
                self.indices,
            )
        else:  # pragma: no cover
            slsqp(
                self.m,
                self.meq,
                self.x,
                xl,
                xu,
                self.fx,
                self.c,
                self.g,
                self.a,
                self.acc,
                self.majiter,
                self.mode_arr,
                self.w,
                self.jw,
                *self.scalars,
                *self.int_scalars,
            )
        return self.mode

    @property
    def mode(self) -> int:
        r"""The mode of the core, see ``step``."""
        if uses_c_implementation:
            return int(self.state_dict["mode"])
        return int(self.mode_arr)  # pragma: no cover

    @property
    def iteration(self) -> int:
        r"""The number of (major) iterations so far."""
        if uses_c_implementation:
            return int(self.state_dict["iter"])
        return int(self.majiter)  # pragma: no cover

    @property
    def jac(self) -> np.ndarray:
        r"""The gradient at the current point."""
        return self.g[: self.n].copy()

    @property
    def multipliers(self) -> np.ndarray | None:
        r"""The KKT multipliers of the constraints (not available before 1.16)."""
        if uses_c_implementation:
            return self.mult[: self.m].copy()
        return None  # pragma: no cover


def fmin_slsqp_batched(
    func: Callable[..., tuple[np.ndarray, np.ndarray]],
    x0: np.ndarray,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    constraints: Sequence[BatchedConstraint] = (),
    maxiter: int = 100,
    ftol: float | None = None,
    tol: float | None = None,
    disp: bool = False,
    callback: Callable | None = None,
    pass_batch_indices: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[OptimizeResult]]:
    r"""Minimize a batched function with SLSQP, subject to batched constraints.

    Each of the ``b`` rows of ``x0`` is optimized as an independent problem with
    its own SLSQP state, but all evaluations requested at the same time are made
    with one call to ``func``. We assume that ``func`` is batched, i.e. that it
    returns an array of shape ``k`` of independent function values and an array
    of shape ``k x n`` of gradients, when passed an array of shape ``k x n``,
    ``k <= b``.

    Args:
        func: The function to minimize, ``func(X) -> (f, g)``, see above.
        x0: The starting points of shape ``b x n``.
        bounds: ``(min, max)`` pairs for each element of a row, shared by all
            rows. Use None or +-inf for one of ``min`` or ``max`` when there is no
            bound in that direction.
        constraints: Constraints shared (as functions) by all rows, see
            ``BatchedConstraint``.
        maxiter: The maximum number of iterations (per row).
        ftol: The precision target for the value of ``f`` in the stopping
            criterion, see ``scipy.optimize.minimize(..., method="SLSQP")``.
            Default is 1e-6.
        tol: An alias for ``ftol``, used if ``ftol`` is not given (as the ``tol``
            argument of ``scipy.optimize.minimize`` for SLSQP).
        disp: If True, print a convergence message for each row.
        callback: Called after each iteration of each row as ``callback(xk)``,
            where ``xk`` is the current point of that row, or as
            ``callback(intermediate_result)`` (see ``scipy.optimize.minimize``).
            It can halt the optimization of that row by raising ``StopIteration``.
        pass_batch_indices: If True, ``func`` is called with an additional kwarg
            ``batch_indices``, a list as long as the current batch, which indexes
            into the original batch given by ``x0``.

    Returns:
        A three-element tuple containing

        - The solutions of shape ``b x n``.
        - The function values at the solutions of shape ``b``.
        - A list of ``b`` ``scipy.optimize.OptimizeResult``.
    """
    # build options
    callback = _wrap_callback(callback)
    if ftol is None:
        ftol = tol if tol is not None else 1e-6
    opts = {
        "maxiter": maxiter,
        "ftol": ftol,
        "disp": disp,
        "callback": callback,
        "pass_batch_indices": pass_batch_indices,
    }

    results = _minimize_slsqp_batched(
        func, x0, bounds=bounds, constraints=constraints, **opts
    )
    fs = [res["fun"] for res in results]
    xs = [res["x"] for res in results]

    return np.stack(xs), np.stack(fs), results


def _minimize_slsqp_batched(
    fun: Callable[..., tuple[np.ndarray, np.ndarray]],
    x0: np.ndarray,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    constraints: Sequence[BatchedConstraint] = (),
    maxiter: int = 100,
    ftol: float = 1e-6,
    disp: bool = False,
    callback: Callable | None = None,
    pass_batch_indices: bool = False,
    **unknown_options: Any,
) -> list[OptimizeResult]:
    r"""Minimize a batch of independent problems with SLSQP.

    This follows ``scipy.optimize._slsqp_py._minimize_slsqp``, with one SLSQP
    state per row of ``x0``.

    Args:
        fun: Accepts a batch of inputs of shape ``k x n`` and returns the tuple of
            the function values of shape ``k`` and gradients of shape ``k x n``.
        x0: The starting points of shape ``b x n``.
        bounds: ``(min, max)`` pairs for each element of a row.
        constraints: Batched constraints, see ``BatchedConstraint``.
        maxiter: The maximum number of iterations.
        ftol: The precision target for the value of ``f`` in the stopping
            criterion.
        disp: If True, print a convergence message for each row.
        callback: A "wrapped" callback function called after each iteration
            for each row, see ``fmin_slsqp_batched``.
        pass_batch_indices: If True, ``fun`` is called with an additional kwarg
            ``batch_indices``, see ``fmin_slsqp_batched``.
        unknown_options: Unknown options, which raise a warning (as in SciPy).

    Returns:
        A list of ``b`` ``scipy.optimize.OptimizeResult``.
    """
    _check_unknown_options(unknown_options)

    x0s = np.asarray(x0, dtype=np.float64)
    assert x0s.ndim == 2, "x0 must be a 2-D array"
    (b, n) = x0s.shape

    # Decompose bounds into lower and upper bounds, as SciPy does.
    if bounds is None or len(bounds) == 0:
        lo, hi = np.full(n, -np.inf), np.full(n, np.inf)
    elif len(bounds) != n:
        raise ValueError(f"length of x0 != length of bounds, {n} != len({bounds})")
    else:
        lo, hi = (np.asarray(bnd, dtype=np.float64) for bnd in old_bound_to_new(bounds))
        if (lo > hi).any():
            raise ValueError(
                "SLSQP - one of the lower bounds is greater than an upper bound."
            )
    # Mark infinite bounds with nans; the core expects this.
    xl = np.where(np.isfinite(lo), lo, np.nan)
    xu = np.where(np.isfinite(hi), hi, np.nan)

    # gh11403 SLSQP sometimes exceeds bounds by 1 or 2 ULP, make sure this
    # doesn't get sent to the func/grad evaluator (as done in SciPy).
    def clip(x: np.ndarray) -> np.ndarray:
        return np.clip(x, lo, hi)

    constraint_funs: dict[str, list[Callable]] = {"eq": [], "ineq": []}
    for i, constraint in enumerate(constraints):
        try:
            constraint_type = constraint["type"].lower()
        except KeyError as e:
            raise KeyError(f"Constraint {i} has no type defined.") from e
        except TypeError as e:
            raise TypeError("Constraints must be defined using a dictionary.") from e
        except AttributeError as e:
            raise TypeError("Constraint's type must be a string.") from e
        if constraint_type not in constraint_funs:
            raise ValueError(f"Unknown constraint type '{constraint['type']}'.")
        constraint_funs[constraint_type].append(constraint["fun"])

    def func_and_grad_and_constraints(
        X: np.ndarray, batch_indices: list[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """f [k], g [k, n], c [k, m], J [k, m, n] and meq for the rows of X."""
        if pass_batch_indices:
            f, g = fun(X, batch_indices=batch_indices)
        else:
            f, g = fun(X)
        k = len(X)
        # The core expects equality constraints first.
        outs_eq = [cfun(X) for cfun in constraint_funs["eq"]]
        outs = outs_eq + [cfun(X) for cfun in constraint_funs["ineq"]]
        c = np.concatenate(
            [np.zeros((k, 0))] + [np.reshape(o[0], (k, -1)) for o in outs], axis=1
        )
        J = np.concatenate(
            [np.zeros((k, 0, n))] + [np.reshape(o[1], (k, -1, n)) for o in outs],
            axis=1,
        )
        meq = sum(np.reshape(o[0], (k, -1)).shape[1] for o in outs_eq)
        f = np.asarray(f, dtype=np.float64).reshape(k)
        g = np.asarray(g, dtype=np.float64).reshape(k, n)
        return f, g, c, J, meq

    # mode is zero on entry, so evaluate objective, constraints and gradients.
    # This also tells us the number of constraints.
    X0 = clip(x0s)
    f0, g0, c0, J0, meq = func_and_grad_and_constraints(X0, list(range(b)))
    states = [
        OptimState(
            X0[i],
            m=c0.shape[1],
            meq=meq,
            maxiter=maxiter,
            ftol=ftol,
            cache=(f0[i], g0[i], c0[i], J0[i]),
        )
        for i in range(b)
    ]

    while not all(state.done for state in states):
        # step every live state until it needs an evaluation (or is done)
        stepped = [i for i, state in enumerate(states) if not state.done]
        do_forward = []
        for i in stepped:
            state = states[i]
            if abs(state.step(xl, xu)) == 1 and not np.array_equal(
                state.cache_x, clip(state.x)
            ):
                do_forward.append(i)

        # evaluate all requested points at once
        if do_forward:
            total_x = np.stack([clip(states[i].x) for i in do_forward])
            total_f, total_g, total_c, total_J, _ = func_and_grad_and_constraints(
                total_x, do_forward
            )
            for func_i, i in enumerate(do_forward):
                states[i].cache_x = total_x[func_i]
                states[i].cache = (
                    total_f[func_i],
                    total_g[func_i],
                    total_c[func_i],
                    total_J[func_i],
                )

        for i in stepped:
            state = states[i]
            f, g, c, J = state.cache
            if state.mode == 1:  # objective and constraint evaluation required
                state.set_values(f, c)
            elif state.mode == -1:  # gradient evaluation required
                state.set_gradients(g, J)
            else:  # the core has finished
                state.done = True

            if state.iteration > state.prev_iteration:
                # call callback if major iteration has incremented
                state.prev_iteration = state.iteration
                intermediate_result = OptimizeResult(x=np.copy(state.x), fun=state.fx)
                if _call_callback_maybe_halt(callback, intermediate_result):
                    state.done = True

    results = []
    for state in states:
        mode = state.mode
        if disp:
            print(f"{exit_modes[mode]}    (Exit mode {mode})")
            print("            Current function value:", state.fx)
            print("            Iterations:", state.iteration)
            print("            Function evaluations:", state.nfev)
            print("            Gradient evaluations:", state.njev)
        results.append(
            OptimizeResult(
                x=state.x,
                fun=state.fx,
                jac=state.jac,
                nit=state.iteration,
                nfev=state.nfev,
                njev=state.njev,
                status=mode,
                message=exit_modes[mode],
                success=(mode == 0),
                multipliers=state.multipliers,
            )
        )
    return results

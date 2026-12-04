#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""
Three-point infill: one candidate per signed confidence-bound criterion.

For each of the criteria ``b = 0``, ``b = +1`` and ``b = -1`` of
:class:`SignedConfidenceBound`, one candidate is optimized on its own. The
criteria do not see each other's candidates. Candidates that coincide within
the tolerance are merged, so the batch holds one to three distinct rows. The
per-criterion candidates and values are also returned.

Contributor: julienlau
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, NamedTuple

import numpy as np
import torch
from botorch.models.model import Model
from botorch.optim import optimize_acqf
from botorch_community.acquisition.signed_confidence_bound import SignedConfidenceBound
from torch import Tensor

THREE_POINT_INFILL_B_VALUES = (0.0, 1.0, -1.0)
NUM_RESTARTS = 20
RAW_SAMPLES = 1024


class ThreePointInfillResult(NamedTuple):
    r"""Result of :func:`optimize_acqf_three_point_infill`.

    Attributes:
        candidates: A ``k x d`` tensor of the distinct batch rows, with
            ``1 <= k <= 3``. Each row is the candidate of its earliest criterion.
        values: A tensor of shape ``(k,)`` holding the criterion value of the
            criterion that keeps each row.
        criteria: A tuple of ``k`` tuples of floats. For each row, the ``b``
            values of every criterion that produced it, in the order ``b = 0``,
            ``+1``, ``-1``.
        criterion_candidates: A ``3 x d`` tensor with one candidate per
            criterion, in the order ``b = 0``, ``+1``, ``-1``.
        criterion_values: A tensor of shape ``(3,)`` holding each criterion's
            value at its candidate.
    """

    candidates: Tensor
    values: Tensor
    criteria: tuple[tuple[float, ...], ...]
    criterion_candidates: Tensor
    criterion_values: Tensor


def _is_real(value: object) -> bool:
    if isinstance(value, Tensor):
        return value.dim() == 0 and not value.is_complex() and value.dtype != torch.bool
    if isinstance(value, Decimal):
        return True
    array = np.asarray(value)
    return array.ndim == 0 and array.dtype.kind in "iuf"


def optimize_acqf_three_point_infill(
    model: Model,
    bounds: Tensor,
    tolerance: float = 1e-3,
    **optimize_kwargs: Any,
) -> ThreePointInfillResult:
    r"""Optimize one candidate for each signed confidence-bound criterion.

    For each ``b`` in ``(0.0, 1.0, -1.0)``, in that order, this maximizes
    ``SignedConfidenceBound(model=model, b=b)`` over ``bounds`` with ``q=1``
    and no pending points. Candidates that coincide are merged into one batch
    row, so the batch holds only distinct candidates.

    Args:
        model: A fitted single-output GP model.
        bounds: A ``2 x d`` tensor of lower and upper bounds for each feature,
            as in :func:`botorch.optim.optimize_acqf`.
        tolerance: The largest absolute difference over the coordinates, between
            two candidates in normalized box coordinates
            ``(x - lower) / (upper - lower)``, that still counts as coincident.
            Must be a non-negative number. Defaults to ``1e-3``; pass another
            value to override it.
        optimize_kwargs: The constraint and optimizer arguments of
            :func:`botorch.optim.optimize_acqf`, such as
            ``inequality_constraints``, ``equality_constraints``,
            ``nonlinear_inequality_constraints``, ``fixed_features``,
            ``options`` and ``post_processing_func``. They are applied to each
            criterion. Defaults are ``num_restarts=20`` and ``raw_samples=1024``,
            and either can be overridden. ``return_best_only`` and
            ``return_acq_values`` must stay ``True`` so each criterion returns
            one candidate and its acquisition value.

    Returns:
        A :class:`ThreePointInfillResult`. Walking the criteria in the order
        ``b = 0``, ``+1``, ``-1``, each candidate joins the earliest batch row
        within ``tolerance`` of it, or starts a new row. A merged row keeps the
        location of the earliest criterion that produced it.
    """
    try:
        valid = _is_real(tolerance) and bool(tolerance >= 0)
        if valid:
            tolerance = float(tolerance)
    except (ArithmeticError, TypeError, RuntimeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("tolerance must be a non-negative number.")

    if not optimize_kwargs.get("return_best_only", True) or not optimize_kwargs.get(
        "return_acq_values", True
    ):
        raise ValueError(
            "return_best_only and return_acq_values must stay True: "
            "each criterion needs one candidate."
        )

    candidates = []
    values = []
    for b in THREE_POINT_INFILL_B_VALUES:
        acq_function = SignedConfidenceBound(model=model, b=b)
        candidate, value = optimize_acqf(
            acq_function=acq_function,
            bounds=bounds,
            q=1,
            **{
                "num_restarts": NUM_RESTARTS,
                "raw_samples": RAW_SAMPLES,
                **optimize_kwargs,
            },
        )
        candidates.append(candidate)
        values.append(value)
    criterion_candidates = torch.cat(candidates, dim=0)
    criterion_values = torch.stack(values)

    lower, upper = bounds
    span = upper - lower
    span = torch.where(span > 0, span, torch.ones_like(span))
    unit = (criterion_candidates - lower) / span
    rows = []
    criteria = []
    for i, b in enumerate(THREE_POINT_INFILL_B_VALUES):
        for j, row in enumerate(rows):
            if (unit[i] - unit[row]).abs().max() <= tolerance:
                criteria[j].append(b)
                break
        else:
            rows.append(i)
            criteria.append([b])
    return ThreePointInfillResult(
        candidates=criterion_candidates[rows],
        values=criterion_values[rows],
        criteria=tuple(tuple(row_criteria) for row_criteria in criteria),
        criterion_candidates=criterion_candidates,
        criterion_values=criterion_values,
    )

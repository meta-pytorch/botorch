#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""
Three-point infill: one candidate per signed confidence-bound criterion.

For each of the criteria ``b = 0``, ``b = +1`` and ``b = -1`` of
:class:`SignedConfidenceBound`, one candidate is optimized on its own. The
criteria do not see each other's candidates.

Contributor: julienlau
"""

from __future__ import annotations

import torch
from botorch.models.model import Model
from botorch.optim import optimize_acqf
from botorch_community.acquisition.signed_confidence_bound import SignedConfidenceBound
from torch import Tensor

THREE_POINT_INFILL_B_VALUES = (0.0, 1.0, -1.0)
NUM_RESTARTS = 20
RAW_SAMPLES = 1024


def optimize_acqf_three_point_infill(
    model: Model,
    bounds: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Optimize one candidate for each signed confidence-bound criterion.

    For each ``b`` in ``(0.0, 1.0, -1.0)``, in that order, this maximizes
    ``SignedConfidenceBound(model=model, b=b)`` over ``bounds`` with ``q=1``
    and no pending points.

    Args:
        model: A fitted single-output GP model.
        bounds: A ``2 x d`` tensor of lower and upper bounds for each feature,
            as in :func:`botorch.optim.optimize_acqf`.

    Returns:
        A two-element tuple ``(candidates, values)``. ``candidates`` is a
        ``3 x d`` tensor with one row per criterion, in the order ``b = 0``,
        ``+1``, ``-1``. ``values`` is a tensor of shape ``(3,)`` holding each
        criterion's value at its candidate.
    """
    candidates = []
    values = []
    for b in THREE_POINT_INFILL_B_VALUES:
        acq_function = SignedConfidenceBound(model=model, b=b)
        candidate, value = optimize_acqf(
            acq_function=acq_function,
            bounds=bounds,
            q=1,
            num_restarts=NUM_RESTARTS,
            raw_samples=RAW_SAMPLES,
        )
        candidates.append(candidate)
        values.append(value)
    return torch.cat(candidates, dim=0), torch.stack(values)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Matched PBGI / LogEIPC stopping on an explicitly finite candidate set.

See [Xie2026stopping]_ for the stopping rule.

References:

.. [Xie2026stopping]
    Q. Xie, L. Cai, A. Terenin, P. I. Frazier, and Z. Scully.
    Cost-aware Stopping for Bayesian Optimization. ICML, 2026.
    https://arxiv.org/abs/2507.12453

Contributor: QianJaneXie
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from botorch_community.acquisition.log_ei_puc import LogExpectedImprovementPerUnitCost
from torch import Tensor


@dataclass(frozen=True)
class CostAwareStoppingResult:
    """Stop decision and maximum log(EI / effective cost) on eligible points."""

    should_stop: bool
    max_log_eipc: float
    num_candidates: int


def evaluate_stopping(
    log_eipc: LogExpectedImprovementPerUnitCost,
    X_remaining: Tensor,
) -> CostAwareStoppingResult:
    r"""Check the matched rule before evaluating another candidate.

    Args:
        log_eipc: Expected-cost LogEIPC using the current posterior and incumbent.
            Must have inverse_cost=False, for either objective direction.
        X_remaining: The entire remaining finite domain, shape ``n x d``.
            Already evaluated and otherwise ineligible points must be removed.

    Returns:
        A stop decision. Stop on equality or an empty candidate set. This is
        exhaustive only for the supplied finite domain; a grid is not a global
        certificate for a continuous domain. Invalid acquisition values raise.
    """
    if type(log_eipc) is not LogExpectedImprovementPerUnitCost:
        raise TypeError("Stopping requires LogExpectedImprovementPerUnitCost.")
    if log_eipc.inverse_cost:
        raise ValueError("Matched stopping requires inverse_cost=False.")
    if X_remaining.ndim != 2:
        raise ValueError("X_remaining must have shape n x d.")
    n = X_remaining.shape[0]
    if n == 0:
        return CostAwareStoppingResult(True, float("-inf"), 0)
    with torch.no_grad():
        values = log_eipc(X_remaining.unsqueeze(-2))
    if values.shape != torch.Size([n]):
        raise ValueError("Stopping expects one unbatched policy and n values.")
    if torch.isnan(values).any() or torch.isposinf(values).any():
        raise ValueError("Invalid LogEIPC values; cannot make a stopping decision.")
    maximum = values.max().item()
    return CostAwareStoppingResult(maximum <= 0, maximum, n)

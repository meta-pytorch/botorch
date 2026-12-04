#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""
Signed confidence-bound acquisition function for single-outcome GP models.

The criterion is ``b * sigma(x) - mu(x)``, where ``mu`` and ``sigma`` are the
posterior mean and standard deviation at ``x``. It is maximized, so minimizing
the bound ``mu(x) - b * sigma(x)`` is the same as maximizing this criterion.
The coefficient ``b`` is a real scalar of any sign: ``b = 0`` gives the negated
posterior mean, and ``b = 1`` gives the negated posterior mean plus the posterior
standard deviation (the upper confidence bound with ``beta = 1``, with
``maximize=False``).

Contributor: julienlau
"""

from __future__ import annotations

import torch
from botorch.acquisition.analytic import AnalyticAcquisitionFunction
from botorch.acquisition.objective import PosteriorTransform
from botorch.models.model import Model
from botorch.utils.transforms import (
    average_over_ensemble_models,
    t_batch_mode_transform,
)
from torch import Tensor


class SignedConfidenceBound(AnalyticAcquisitionFunction):
    r"""Single-outcome signed confidence bound.

    Analytic criterion ``b * sigma(x) - mu(x)``, where ``mu`` and ``sigma`` are the
    posterior mean and standard deviation of the model at ``x``. It is maximized.
    Only supports the case of ``q=1`` (i.e. greedy, non-batch selection of design
    points). The model must be single-outcome.

    Example:
        >>> model = SingleTaskGP(train_X, train_Y)
        >>> acqf = SignedConfidenceBound(model, b=-1.0)
        >>> values = acqf(test_X)
    """

    def __init__(
        self,
        model: Model,
        b: float | Tensor,
        posterior_transform: PosteriorTransform | None = None,
    ) -> None:
        r"""Single-outcome signed confidence bound.

        Args:
            model: A fitted single-outcome GP model (must be in batch mode if
                candidate sets X will be).
            b: A real scalar of any sign, the weight of the posterior standard
                deviation in the criterion ``b * sigma - mu``.
            posterior_transform: A PosteriorTransform. If using a multi-output model,
                a PosteriorTransform that transforms the multi-output posterior into a
                single-output posterior is required.
        """
        super().__init__(model=model, posterior_transform=posterior_transform)
        self.register_buffer("b", torch.as_tensor(b, dtype=torch.double))

    @t_batch_mode_transform(expected_q=1)
    @average_over_ensemble_models
    def forward(self, X: Tensor) -> Tensor:
        r"""Evaluate the signed confidence bound on the candidate set X.

        Args:
            X: A ``(b1 x ... bk) x 1 x d``-dim batched tensor of
                ``d``-dim design points.

        Returns:
            A ``(b1 x ... bk)``-dim tensor of signed confidence bound
                values at the given design points ``X``.
        """
        mean, sigma = self._mean_and_sigma(X)  # (b1 x ... x bk) x 1
        value = self.b * sigma - mean
        return value.squeeze(-1)

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Pandora's Box Gittins Index (PBGI), with a stable log-EI root solve.

See [Xie2024pbgi]_ for PBGI and [Xie2026stopping]_ for matched stopping.

References:

.. [Xie2024pbgi]
    Q. Xie, R. Astudillo, P. I. Frazier, Z. Scully, and A. Terenin.
    Cost-aware Bayesian Optimization via the Pandora's Box Gittins Index.
    NeurIPS, 2024. https://arxiv.org/abs/2406.20062

.. [Xie2026stopping]
    Q. Xie, L. Cai, A. Terenin, P. I. Frazier, and Z. Scully.
    Cost-aware Stopping for Bayesian Optimization. ICML, 2026.
    https://arxiv.org/abs/2507.12453

Contributor: QianJaneXie
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from botorch.acquisition.analytic import _log_ei_helper, AnalyticAcquisitionFunction
from botorch.models.model import Model
from botorch.utils.transforms import t_batch_mode_transform
from botorch_community.acquisition._cost import log_effective_cost, validate_cost_inputs
from torch import Tensor
from torch.autograd.function import once_differentiable


class _GaussianReservationValue(torch.autograd.Function):
    """Solve EI(g) = cost and differentiate by the implicit function theorem."""

    @staticmethod
    def forward(ctx, mean: Tensor, sigma: Tensor, log_cost: Tensor) -> Tensor:
        log_ratio = log_cost - sigma.log()
        # h(u) = phi(u) + u Phi(u). h is strictly increasing.
        # For r = cost / sigma, h(-sqrt(max(-2 log r, 0))) < r < h(r).
        lower = (-2 * log_ratio).clamp_min(0).sqrt().neg()
        upper = log_ratio.exp()
        if not torch.isfinite(upper).all():
            raise ValueError("Cost / posterior sigma is outside the numeric range.")
        for _ in range(80 if mean.dtype == torch.float64 else 40):
            midpoint = lower + (upper - lower) / 2
            below = _log_ei_helper(midpoint) < log_ratio
            lower = torch.where(below, midpoint, lower)
            upper = torch.where(below, upper, midpoint)
        u = lower + (upper - lower) / 2
        ctx.save_for_backward(u, sigma)
        return mean - sigma * u

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        u, sigma = ctx.saved_tensors
        log_cdf = torch.special.log_ndtr(u)
        log_pdf = -0.5 * u.square() - 0.5 * math.log(2 * math.pi)
        d_sigma = (log_pdf - log_cdf).exp()
        d_log_cost = -sigma * (_log_ei_helper(u) - log_cdf).exp()
        return grad_output, grad_output * d_sigma, grad_output * d_log_cost


class PandoraBoxGittinsIndex(AnalyticAcquisitionFunction):
    r"""q=1 PBGI using known cost or expected lognormal cost.

    In maximization, return the reservation value g satisfying EI(x; g) =
    lambda E[c(x)]. In minimization, return **minus** the reservation value,
    so BoTorch's acquisition optimizers always maximize the returned value.
    Provides first derivatives; higher-order derivatives are not supported.
    """

    def __init__(
        self,
        model: Model,
        cost: Callable[[Tensor], Tensor] | None = None,
        log_cost_model: Model | None = None,
        cost_scale: float = 1.0,
        maximize: bool = True,
    ) -> None:
        r"""Initialize PBGI.

        Args:
            model: Single-output model with a Gaussian objective posterior.
            cost: Known positive cost, mapping ``... x d`` inputs to ``...``.
                Mutually exclusive with log_cost_model. Defaults to unit cost.
            log_cost_model: Gaussian model of log cost, as in LogEIPC.
            cost_scale: Positive lambda converting costs into objective units.
            maximize: Whether the objective is maximized. If False, negate
                the raw minimization index before returning it.
        """
        validate_cost_inputs(model, cost, log_cost_model, cost_scale)
        super().__init__(model=model)
        self.cost = cost
        self.log_cost_model = log_cost_model
        self.cost_scale = cost_scale
        self.maximize = maximize

    @t_batch_mode_transform(expected_q=1)
    def forward(self, X: Tensor) -> Tensor:
        r"""Evaluate the Pandora's Box Gittins Index.

        Args:
            X: A ``... x 1 x d`` tensor of candidate points.

        Returns:
            A tensor of indices with shape ``...``, negated for minimization.
        """
        mean, sigma = self._mean_and_sigma(X)
        mean = mean.squeeze(-1) * (1 if self.maximize else -1)
        sigma = sigma.squeeze(-1)
        log_cost = log_effective_cost(
            X, self.cost, self.log_cost_model, self.cost_scale
        )
        mean, sigma, log_cost = torch.broadcast_tensors(mean, sigma, log_cost)
        return _GaussianReservationValue.apply(mean, sigma, log_cost)

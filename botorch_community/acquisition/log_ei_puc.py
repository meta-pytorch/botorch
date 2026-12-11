# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Log expected improvement per unit cost (LogEIPC).

Combines EI-per-cost [Snoek2012practical]_ [Astudillo2021budgeted]_ with
stable LogEI [Ament2023logei]_. See [Xie2024pbgi]_ for cost-aware LogEI and
[Xie2026stopping]_ for its matched stopping rule.

References:

.. [Snoek2012practical]
    J. Snoek, H. Larochelle, and R. P. Adams.
    Practical Bayesian Optimization of Machine Learning Algorithms.
    NeurIPS, 2012. https://arxiv.org/abs/1206.2944

.. [Astudillo2021budgeted]
    R. Astudillo, D. R. Jiang, M. Balandat, E. Bakshy, and P. I. Frazier.
    Multi-Step Budgeted Bayesian Optimization with Unknown Evaluation Costs.
    NeurIPS, 2021. https://arxiv.org/abs/2111.06537

.. [Xie2024pbgi]
    Q. Xie, R. Astudillo, P. I. Frazier, Z. Scully, and A. Terenin.
    Cost-aware Bayesian Optimization via the Pandora's Box Gittins Index.
    NeurIPS, 2024. https://arxiv.org/abs/2406.20062

.. [Xie2026stopping]
    Q. Xie, L. Cai, A. Terenin, P. I. Frazier, and Z. Scully.
    Cost-aware Stopping for Bayesian Optimization. ICML, 2026.
    https://arxiv.org/abs/2507.12453

.. [Ament2023logei]
    S. Ament, S. Daulton, D. Eriksson, M. Balandat, and E. Bakshy.
    Unexpected Improvements to Expected Improvement for Bayesian Optimization.
    NeurIPS, 2023. https://arxiv.org/abs/2310.20708

Contributor: QianJaneXie
"""

from __future__ import annotations

from collections.abc import Callable

from botorch.acquisition.analytic import _log_ei_helper, LogExpectedImprovement
from botorch.models.model import Model
from botorch.utils.transforms import t_batch_mode_transform
from botorch_community.acquisition._cost import log_effective_cost, validate_cost_inputs
from torch import Tensor


class LogExpectedImprovementPerUnitCost(LogExpectedImprovement):
    r"""Analytic q=1 LogEIPC with expected cost by default.

    ``inverse_cost=False`` computes ``log(EI) - log(lambda E[c])``.
    ``inverse_cost=True`` computes ``log(EI) + log(E[1/c]) - log(lambda)``.
    The expected-cost version supports matched stopping [Xie2026stopping]_.
    The inverse formula equals log(E[I/c]) only under conditional independence.
    """

    def __init__(
        self,
        model: Model,
        best_f: float | Tensor,
        cost: Callable[[Tensor], Tensor] | None = None,
        log_cost_model: Model | None = None,
        cost_scale: float = 1.0,
        maximize: bool = True,
        inverse_cost: bool = False,
    ) -> None:
        r"""Initialize LogEIPC.

        Args:
            model: Single-output model with a Gaussian objective posterior.
            best_f: Best noiseless objective observed, scalar or model-batch tensor.
            cost: Known positive cost, mapping ``... x d`` inputs to ``...``.
                Mutually exclusive with log_cost_model. Defaults to unit cost.
            log_cost_model: Single-output model with a Gaussian posterior for
                log cost. Fit to log observations, without a Log outcome transform.
            cost_scale: Positive lambda converting costs into objective units.
            maximize: Whether the objective is maximized.
            inverse_cost: Use expected inverse cost instead of expected cost.
                Defaults to False. The cost exponent is fixed to one.
        """
        validate_cost_inputs(model, cost, log_cost_model, cost_scale)
        super().__init__(model=model, best_f=best_f, maximize=maximize)
        self.cost = cost
        self.log_cost_model = log_cost_model
        self.cost_scale = cost_scale
        self.inverse_cost = inverse_cost

    @t_batch_mode_transform(expected_q=1)
    def forward(self, X: Tensor) -> Tensor:
        r"""Evaluate log expected improvement per unit cost.

        Args:
            X: A ``... x 1 x d`` tensor of candidate points.

        Returns:
            A tensor of LogEIPC values with shape ``...``.
        """
        mean, sigma = self._mean_and_sigma(X)
        mean, sigma = mean.squeeze(-1), sigma.squeeze(-1)
        u = (mean - self.best_f) / sigma
        if not self.maximize:
            u = -u
        log_ei = _log_ei_helper(u) + sigma.log()
        return log_ei - log_effective_cost(
            X, self.cost, self.log_cost_model, self.cost_scale, self.inverse_cost
        )

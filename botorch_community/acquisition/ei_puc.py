# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Analytic expected improvement per unit cost (EIPC).

EI-per-second originates with [Snoek2012practical]_. The research implementation
credits Raul Astudillo's BudgetedBO (https://github.com/RaulAstudillo06/BudgetedBO).
See log_ei_puc.py for the unknown-cost variants and matched-stopping references.

References:

.. [Snoek2012practical]
    J. Snoek, H. Larochelle, and R. P. Adams.
    Practical Bayesian Optimization of Machine Learning Algorithms.
    NeurIPS, 2012. https://arxiv.org/abs/1206.2944

Contributor: QianJaneXie
"""

from botorch_community.acquisition.log_ei_puc import LogExpectedImprovementPerUnitCost
from torch import Tensor


class ExpectedImprovementPerUnitCost(LogExpectedImprovementPerUnitCost):
    r"""EIPC with the same expected-cost default and arguments as LogEIPC.

    Prefer LogExpectedImprovementPerUnitCost for numerical optimization.
    Exponentiating can underflow in regions of negligible improvement.
    """

    _log = False

    def forward(self, X: Tensor) -> Tensor:
        r"""Evaluate expected improvement per unit cost.

        Args:
            X: A ``... x 1 x d`` tensor of candidate points.

        Returns:
            A tensor of EIPC values with shape ``...``.
        """
        return super().forward(X).exp()

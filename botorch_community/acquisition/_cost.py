# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cost calculations for cost-aware acquisition functions.

Log-cost GP modeling follows Snoek et al. (2012), Section 3.2, and Astudillo
et al. (2021). See log_ei_puc.py for the full references and ratio definitions.

Contributor: QianJaneXie
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from botorch.models.model import Model
from botorch.utils.transforms import is_ensemble
from torch import Tensor


def validate_cost_inputs(
    model: Model,
    cost: Callable[[Tensor], Tensor] | None,
    log_cost_model: Model | None,
    cost_scale: float,
) -> None:
    """Validate the supported single-output Gaussian model configuration."""
    if not math.isfinite(cost_scale) or cost_scale <= 0:
        raise ValueError("cost_scale must be finite and strictly positive.")
    if cost is not None and log_cost_model is not None:
        raise ValueError("Specify either cost or log_cost_model, not both.")
    for m in (model, log_cost_model):
        if m is not None and (m.num_outputs != 1 or is_ensemble(m)):
            raise ValueError("Use single-output Gaussian models, without ensembles.")


def log_effective_cost(
    X: Tensor,
    cost: Callable[[Tensor], Tensor] | None,
    log_cost_model: Model | None,
    cost_scale: float,
    inverse_cost: bool = False,
) -> Tensor:
    r"""Compute log(lambda E[c]) or, optionally, log(lambda / E[1/c]).

    The log-cost model must return a Gaussian posterior for **log cost**,
    not an already exponentiated posterior. A known-cost callable takes
    ``... x d`` inputs (no q dimension) and returns ``...`` positive costs.
    With neither input specified, use unit cost. The cost exponent is one.
    """
    if log_cost_model is not None:
        posterior = log_cost_model.posterior(X)
        mean = posterior.mean.squeeze(-1).squeeze(-1)
        variance = posterior.variance.squeeze(-1).squeeze(-1).clamp_min(0)
        result = mean + (-0.5 if inverse_cost else 0.5) * variance
    elif cost is not None:
        values = torch.as_tensor(cost(X.squeeze(-2)), device=X.device, dtype=X.dtype)
        # Reject extra q / output dimensions rather than silently broadcasting.
        values = torch.broadcast_to(values, X.shape[:-2])
        if not torch.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Known costs must be finite and strictly positive.")
        result = values.log()
    else:
        result = X.new_zeros(X.shape[:-2])
    if not torch.isfinite(result).all():
        raise ValueError("Log effective cost must be finite.")
    return result + math.log(cost_scale)

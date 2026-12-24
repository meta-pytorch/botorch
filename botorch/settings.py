#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""
BoTorch settings.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from botorch.logging import LOG_LEVEL_DEFAULT, logger


class _Flag:
    r"""Base class for context managers for a binary setting."""

    _state: bool = False

    @classmethod
    def on(cls) -> bool:
        return cls._state

    @classmethod
    def off(cls) -> bool:
        return not cls._state

    @classmethod
    def _set_state(cls, state: bool) -> None:
        cls._state = state

    def __init__(self, state: bool = True) -> None:
        self.prev = self.__class__.on()
        self.state = state

    def __enter__(self) -> None:
        self.__class__._set_state(self.state)

    def __exit__(self, *args) -> None:
        self.__class__._set_state(self.prev)


class propagate_grads(_Flag):
    r"""Flag for propagating gradients to model training inputs / training data.

    When set to ``True``, gradients will be propagated to the training inputs.
    This is useful in particular for propagating gradients through fantasy models.
    """

    _state: bool = False


class validate_input_scaling(_Flag):
    r"""Flag for validating input normalization/standardization.

    When set to ``True``, standard botorch models will validate (up to reasonable
    tolerance) that
    (i) none of the inputs contain NaN values
    (ii) the training data (``train_X``) is normalized to the unit cube
    (iii) the training targets (``train_Y``) are standardized (zero mean, unit var)
    No checks (other than the NaN check) are performed for observed variances
    (``train_Y_var``) at this point.
    """

    _state: bool = True


class default_sample_shape:
    r"""Setting for the sample shape of the default sampler of MC acquisition functions.

    MC acquisition functions that are constructed without a ``sampler`` create one
    when they first evaluate a posterior. By default, the sample shape of this
    sampler is specific to the class, e.g. ``torch.Size([512])`` for
    ``MCAcquisitionFunction`` and ``torch.Size([128])`` for
    ``MultiObjectiveMCAcquisitionFunction``. This setting replaces the default of
    all these classes. It has no effect if a ``sampler`` is passed.

    NOTE: The value is read when the acquisition function is constructed. It does
    not affect existing acquisition functions, and it still applies to acquisition
    functions that are evaluated after leaving the context. It does not change the
    number of fantasies or the inner sampler of ``qKnowledgeGradient``.

    Example:
        >>> import torch
        >>> from botorch import settings
        >>> from botorch.acquisition import qSimpleRegret
        >>> from botorch.models import SingleTaskGP
        >>>
        >>> train_X = torch.rand(8, 2, dtype=torch.double)
        >>> model = SingleTaskGP(train_X, train_X.sum(dim=-1, keepdim=True))
        >>> with settings.default_sample_shape(torch.Size([64])):
        ...     acqf = qSimpleRegret(model)
        >>> acqf.sample_shape
        torch.Size([64])
    """

    _value: torch.Size | None = None

    @classmethod
    def value(cls) -> torch.Size | None:
        r"""The current sample shape, or ``None`` if the class defaults are used."""
        return cls._value

    @classmethod
    def _set_value(cls, value: torch.Size | None) -> None:
        cls._value = value

    def __init__(self, sample_shape: Iterable[int] | None) -> None:
        r"""
        Args:
            sample_shape: The sample shape to use. If ``None``, use the defaults of
                the acquisition function classes.
        """
        self.prev: torch.Size | None = None
        self.sample_shape = None if sample_shape is None else torch.Size(sample_shape)

    def __enter__(self) -> None:
        self.prev = self.__class__.value()
        self.__class__._set_value(self.sample_shape)

    def __exit__(self, *args) -> None:
        self.__class__._set_value(self.prev)


class log_level:
    r"""Flag for printing verbose logging statements.

    Applies the given level to logging.getLogger('botorch') calls. For
    instance, when set to logging.INFO, all logger calls of level INFO or
    above will be printed to STDERR
    """

    level: int = LOG_LEVEL_DEFAULT

    @classmethod
    def _set_level(cls, level: int) -> None:
        cls.level = level
        logger.setLevel(level)

    def __init__(self, level: int = LOG_LEVEL_DEFAULT) -> None:
        r"""
        Args:
            level: The log level. Defaults to LOG_LEVEL_DEFAULT.
        """
        self.prev = self.__class__.level
        self.level = level

    def __enter__(self) -> None:
        self.__class__._set_level(self.level)

    def __exit__(self, *args) -> None:
        self.__class__._set_level(self.prev)

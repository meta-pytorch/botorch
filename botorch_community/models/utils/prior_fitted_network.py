#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import gzip
import io
import os
from enum import Enum
from typing import BinaryIO

import torch
import torch.nn as nn
from botorch.logging import logger


class ModelPaths(Enum):
    """Enum for PFN models"""

    pfns4bo_hebo = (
        "https://github.com/automl/PFNs4BO/raw/refs/heads/main/pfns4bo"
        "/final_models/model_hebo_morebudget_9_unused_features_3.pt.gz"
    )
    pfns4bo_bnn = (
        "https://github.com/automl/PFNs4BO/raw/refs/heads/main/pfns4bo"
        "/final_models/model_sampled_warp_simple_mlp_for_hpob_46.pt.gz"
    )


def _load_checkpoint(source: str | BinaryIO, *, legacy: bool) -> nn.Module:
    try:
        if legacy:
            # The legacy checkpoints pickle concrete classes from this package.
            import pfns4bo  # noqa: F401

        return torch.load(source, weights_only=False, map_location=torch.device("cpu"))
    except ModuleNotFoundError as exc:
        if exc.name != "pfns4bo":
            raise
        raise ImportError(
            "This pretrained PFN requires the `pfns4bo` package from "
            "https://github.com/automl/PFNs4BO."
        ) from exc


def download_model(
    model_path: str | ModelPaths,
    proxies: dict[str, str] | None = None,
    cache_dir: str | None = None,
) -> nn.Module:
    """Download and load a trusted PFN model from a URL.

    This uses ``weights_only=False``; only load checkpoints from trusted sources.

    Args:
        model_path: A string representing the URL of the model to load or a ModelPaths
            enum.
        proxies: An optional dictionary mapping from network protocols, e.g. ``http``,
            to proxy addresses.
        cache_dir: The cache dir to use, if not specified we will use
            ``/tmp/botorch_pfn_models``

    Returns:
        A PFN model.
    """
    if isinstance(model_path, ModelPaths):
        model_path = model_path.value
    legacy = model_path in {path.value for path in ModelPaths}

    cache_dir = cache_dir if cache_dir is not None else "/tmp/botorch_pfn_models"
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, model_path.split("/")[-1])

    if not os.path.exists(cache_path):
        # Keep requests optional for callers who use a cached or preloaded model.
        try:
            import requests
        except ModuleNotFoundError as exc:
            if exc.name != "requests":
                raise
            raise ImportError(
                "Downloading PFN models requires `pip install requests`."
            ) from exc

        response = requests.get(model_path, proxies=proxies or None)
        response.raise_for_status()

        # Decompress the gzipped model weights
        with gzip.GzipFile(fileobj=io.BytesIO(response.content)) as gz:
            model = _load_checkpoint(gz, legacy=legacy)

        # Save the model to cache
        torch.save(model, cache_path)
        logger.debug("Model file saved at: ", cache_path)
    else:
        model = _load_checkpoint(cache_path, legacy=legacy)
        logger.debug("Model file loaded from cache: ", cache_path)

    return model

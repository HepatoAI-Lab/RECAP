# Adapted from SCOPE and PAIR-TLS for RECAP (2026). See NOTICE.
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _resolve_factory(spec: str):
    module_name, function_name = spec.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)


def _normalise_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    normalised = {}
    for key, value in state_dict.items():
        for prefix in ("module.", "backbone.", "encoder."):
            key = key.removeprefix(prefix)
        normalised[key] = value
    return normalised


def load_mars_backbone(
    mars_repo: str | Path,
    checkpoint_path: str | Path | None,
    factory: str,
) -> nn.Module:
    repo = Path(mars_repo).resolve()
    if not repo.is_dir():
        raise FileNotFoundError(f"Missing local MARS source directory: {repo}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    model = _resolve_factory(factory)()
    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        weights = state.get("state_dict", state.get("model", state))
        if set(weights) != set(model.state_dict()):
            weights = _normalise_state_dict(weights)
        model.load_state_dict(weights, strict=True)
    return model


def _pool_features(output: Any) -> torch.Tensor:
    if isinstance(output, dict):
        output = output.get("features", output.get("embedding", output.get("last_hidden_state")))
    if isinstance(output, (list, tuple)):
        pooled = [_pool_features(item) for item in output]
        return torch.cat(pooled, dim=-1)
    if not torch.is_tensor(output):
        raise TypeError("MARS-MRI backbone must return a tensor, list/tuple, or feature dictionary")
    if output.dim() == 5:
        return F.adaptive_avg_pool3d(output, 1).flatten(1)
    if output.dim() == 3:
        return output.mean(dim=1)
    if output.dim() == 2:
        return output
    raise ValueError(f"Unsupported MARS-MRI feature shape: {tuple(output.shape)}")

# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
# Licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)
"""Depth metrics adapter aligned with ``run.py`` evaluation logic."""

from __future__ import annotations

import math

import numpy as np
import torch

from ..utils.metric import compute_depth_metrics as compute_run_depth_metrics

EPS = 1e-6


def _to_float_tensor(array: np.ndarray | torch.Tensor) -> torch.Tensor:
    tensor = array if isinstance(array, torch.Tensor) else torch.as_tensor(array)
    return tensor.detach().to(dtype=torch.float32)


def valid_depth_mask(
    gt: np.ndarray | torch.Tensor,
    mask: np.ndarray | torch.Tensor | None = None,
) -> torch.Tensor:
    gt_tensor = _to_float_tensor(gt)
    valid = torch.isfinite(gt_tensor) & (gt_tensor > 0.0)
    if mask is not None:
        valid &= torch.as_tensor(mask, device=gt_tensor.device).bool()
    return valid


def compute_depth_metrics(
    pred: np.ndarray | torch.Tensor,
    gt: np.ndarray | torch.Tensor,
    mask: np.ndarray | torch.Tensor | None = None,
) -> dict[str, float]:
    pred_tensor = _to_float_tensor(pred)
    gt_tensor = _to_float_tensor(gt)
    valid = valid_depth_mask(gt_tensor, mask)
    num_valid = int(valid.sum().item())
    if num_valid == 0:
        return {"abs_rel": math.nan, "mae": math.nan, "rmse": math.nan, "num_valid": 0}

    run_metrics = compute_run_depth_metrics(pred_tensor, gt_tensor, valid)
    pred_clamped = pred_tensor.clamp(min=EPS)
    mae = torch.abs(pred_clamped - gt_tensor)[valid].mean().item()
    return {
        "abs_rel": float(run_metrics["absrel"]),
        "mae": float(mae),
        "rmse": float(run_metrics["rmse"]),
        "num_valid": num_valid,
    }

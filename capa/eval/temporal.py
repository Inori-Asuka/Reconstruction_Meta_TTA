# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
# Licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)
"""Temporal metrics used for video-sequence evaluation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large


def warp_by_flow(source: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    if source.ndim != 4:
        raise ValueError(f"expected source [B,C,H,W], got {tuple(source.shape)}")
    if flow.ndim != 4 or flow.shape[1] != 2:
        raise ValueError(f"expected flow [B,2,H,W], got {tuple(flow.shape)}")
    if source.shape[0] != flow.shape[0] or source.shape[-2:] != flow.shape[-2:]:
        raise ValueError(f"source and flow must share batch/size, got {tuple(source.shape)} vs {tuple(flow.shape)}")

    batch, _, height, width = source.shape
    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=source.device, dtype=source.dtype),
        torch.arange(width, device=source.device, dtype=source.dtype),
        indexing="ij",
    )
    base_grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0).expand(batch, -1, -1, -1)
    sample_grid = base_grid + flow.to(dtype=source.dtype)
    sample_grid[:, 0] = (sample_grid[:, 0] / max(width - 1, 1)) * 2.0 - 1.0
    sample_grid[:, 1] = (sample_grid[:, 1] / max(height - 1, 1)) * 2.0 - 1.0
    sample_grid = sample_grid.permute(0, 2, 3, 1)
    return F.grid_sample(source, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True)


class RAFTFlowEstimator:
    """Thin wrapper around torchvision RAFT large."""

    def __init__(self, device: torch.device, num_flow_updates: int = 12) -> None:
        self.device = device
        self.num_flow_updates = num_flow_updates
        self._weights = Raft_Large_Weights.DEFAULT
        self._preprocess = self._weights.transforms()
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        self._model = raft_large(weights=self._weights, progress=False).to(self.device)
        self._model.eval()
        return self._model

    @torch.inference_mode()
    def estimate_forward_flow(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        if image1.shape != image2.shape:
            raise ValueError(f"input image shapes must match, got {tuple(image1.shape)} vs {tuple(image2.shape)}")
        model = self._ensure_model()
        proc1, proc2 = self._preprocess(image1, image2)
        flow_predictions = model(
            proc1.to(self.device, non_blocking=True),
            proc2.to(self.device, non_blocking=True),
            num_flow_updates=self.num_flow_updates,
        )
        return flow_predictions[-1]


def compute_opw_sequence(
    pred_depth: np.ndarray,
    rgb_frames: np.ndarray,
    flow_estimator: RAFTFlowEstimator,
    beta: float = 50.0,
    pair_batch_size: int = 4,
) -> float:
    pred_depth = np.asarray(pred_depth, dtype=np.float32)
    rgb_frames = np.asarray(rgb_frames)
    if pred_depth.ndim != 3:
        raise ValueError(f"expected pred_depth [T,H,W], got {tuple(pred_depth.shape)}")
    if rgb_frames.ndim != 4 or rgb_frames.shape[0] != pred_depth.shape[0]:
        raise ValueError(f"expected rgb_frames [T,H,W,3], got {tuple(rgb_frames.shape)}")
    if pred_depth.shape[0] < 2:
        return float("nan")

    device = flow_estimator.device
    rgb_tensor = torch.from_numpy(rgb_frames.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    depth_tensor = torch.from_numpy(pred_depth).unsqueeze(1)

    opw_values: list[float] = []
    for start in range(0, pred_depth.shape[0] - 1, pair_batch_size):
        stop = min(start + pair_batch_size, pred_depth.shape[0] - 1)
        current_rgb = rgb_tensor[start:stop].to(device, non_blocking=True)
        next_rgb = rgb_tensor[start + 1 : stop + 1].to(device, non_blocking=True)
        current_depth = depth_tensor[start:stop].to(device, non_blocking=True)
        next_depth = depth_tensor[start + 1 : stop + 1].to(device, non_blocking=True)

        flow_forward = flow_estimator.estimate_forward_flow(current_rgb, next_rgb)
        warped_next_rgb = warp_by_flow(next_rgb, flow_forward)
        warped_next_depth = warp_by_flow(next_depth, flow_forward)

        visibility = torch.exp(-beta * torch.sum((current_rgb - warped_next_rgb) ** 2, dim=1))
        abs_error = torch.abs(current_depth - warped_next_depth).squeeze(1)
        valid = torch.isfinite(current_depth.squeeze(1)) & torch.isfinite(warped_next_depth.squeeze(1))
        valid &= (current_depth.squeeze(1) > 0.0) & (warped_next_depth.squeeze(1) > 0.0)

        for batch_index in range(current_rgb.shape[0]):
            pair_valid = valid[batch_index]
            if not torch.any(pair_valid):
                continue
            weighted_error = visibility[batch_index] * abs_error[batch_index]
            opw_values.append(float(weighted_error[pair_valid].mean().item() * 100.0))

    if not opw_values:
        return float("nan")
    return float(np.mean(opw_values))

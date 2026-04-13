# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
# Licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)
"""Sparse depth condition builders used in CAPA paper reproduction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConditionResult:
    sparse_depth: np.ndarray
    sparse_mask: np.ndarray
    num_points_before_noise: int
    num_points_after_noise: int
    num_points_after_backfill: int
    noise_applied: bool
    backfilled: bool


def detect_sift_xy(rgb: np.ndarray) -> np.ndarray:
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detector = cv2.SIFT_create() if hasattr(cv2, "SIFT_create") else cv2.SIFT.create()
    keypoints = detector.detect(gray, None)
    if not keypoints:
        return np.zeros((0, 2), dtype=np.int32)
    xy = np.array(
        [[int(round(keypoint.pt[0])), int(round(keypoint.pt[1]))] for keypoint in keypoints],
        dtype=np.int32,
    )
    xy[:, 0] = np.clip(xy[:, 0], 0, rgb.shape[1] - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, rgb.shape[0] - 1)
    return np.unique(xy, axis=0)


def sample_random_xy(
    valid_mask: np.ndarray,
    num_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    flat_valid = np.flatnonzero(valid_mask.reshape(-1))
    if flat_valid.size == 0:
        return np.zeros((0, 2), dtype=np.int32)
    sample_size = min(num_points, flat_valid.size)
    chosen = rng.choice(flat_valid, size=sample_size, replace=False)
    ys, xs = np.unravel_index(chosen, valid_mask.shape)
    return np.stack([xs, ys], axis=1).astype(np.int32)


def xy_to_depth_values(depth_m: np.ndarray, xy: np.ndarray) -> np.ndarray:
    if xy.size == 0:
        return np.zeros((0,), dtype=np.float32)
    return depth_m[xy[:, 1], xy[:, 0]].astype(np.float32)


def dense_mask_to_xy(depth_m: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yx = np.argwhere(mask)
    if yx.size == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float32)
    xy = yx[:, [1, 0]].astype(np.int32)
    depth_values = depth_m[yx[:, 0], yx[:, 1]].astype(np.float32)
    return xy, depth_values


def sparse_xy_depth_to_dense(
    shape: tuple[int, int],
    xy: np.ndarray,
    depth_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    sparse_depth = np.zeros(shape, dtype=np.float32)
    sparse_mask = np.zeros(shape, dtype=bool)
    if xy.size:
        sparse_mask[xy[:, 1], xy[:, 0]] = True
        sparse_depth[xy[:, 1], xy[:, 0]] = depth_values.astype(np.float32, copy=False)
    return sparse_depth, sparse_mask


def ensure_min_sparse_points(
    xy: np.ndarray,
    depth_values: np.ndarray,
    dense_depth_m: np.ndarray,
    valid_mask: np.ndarray,
    min_points: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if xy.shape[0] >= min_points:
        return xy, depth_values

    flat_valid = np.flatnonzero(valid_mask.reshape(-1))
    if flat_valid.size == 0:
        return xy, depth_values

    existing = set((int(x), int(y)) for x, y in xy.tolist())
    candidates: list[tuple[int, int]] = []
    for flat_index in flat_valid.tolist():
        y, x = np.unravel_index(flat_index, valid_mask.shape)
        key = (int(x), int(y))
        if key not in existing:
            candidates.append(key)
    if not candidates:
        return xy, depth_values

    needed = min(min_points - xy.shape[0], len(candidates))
    chosen_indices = rng.choice(len(candidates), size=needed, replace=False)
    extra_xy = np.array([candidates[index] for index in chosen_indices], dtype=np.int32)
    extra_depth = xy_to_depth_values(dense_depth_m, extra_xy)

    if xy.size == 0:
        return extra_xy, extra_depth
    return np.concatenate([xy, extra_xy], axis=0), np.concatenate([depth_values, extra_depth], axis=0)


def inject_noise(
    depth_values: np.ndarray,
    dense_depth_m: np.ndarray,
    noise_probability: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, bool]:
    if noise_probability <= 0.0 or depth_values.size == 0:
        return depth_values.astype(np.float32, copy=True), False

    dense_valid = dense_depth_m[dense_depth_m > 0]
    if dense_valid.size == 0:
        return depth_values.astype(np.float32, copy=True), False

    depth_min = float(np.percentile(dense_valid, 10))
    depth_max = float(np.percentile(dense_valid, 90))
    if depth_max <= depth_min:
        return depth_values.astype(np.float32, copy=True), False

    noisy = depth_values.astype(np.float32, copy=True)
    noise_mask = rng.random(depth_values.shape[0]) < noise_probability
    if not np.any(noise_mask):
        return noisy, False
    noisy[noise_mask] = rng.uniform(depth_min, depth_max, size=int(noise_mask.sum())).astype(np.float32)
    return noisy, True


def finalize_sparse_condition(
    xy: np.ndarray,
    depth_values: np.ndarray,
    *,
    gt_depth_m: np.ndarray,
    valid_mask: np.ndarray,
    rng: np.random.Generator,
    noise_probability: float,
    apply_noise: bool = True,
    min_points: int = 5,
) -> ConditionResult:
    before_noise = int(xy.shape[0])
    xy, depth_values = ensure_min_sparse_points(
        xy,
        depth_values,
        gt_depth_m,
        valid_mask,
        min_points,
        rng,
    )
    after_backfill = int(xy.shape[0])

    if apply_noise:
        depth_values, noise_applied = inject_noise(depth_values, gt_depth_m, noise_probability, rng)
    else:
        noise_applied = False

    sparse_depth, sparse_mask = sparse_xy_depth_to_dense(gt_depth_m.shape, xy, depth_values)
    return ConditionResult(
        sparse_depth=sparse_depth,
        sparse_mask=sparse_mask,
        num_points_before_noise=before_noise,
        num_points_after_noise=int(sparse_mask.sum()),
        num_points_after_backfill=after_backfill,
        noise_applied=noise_applied,
        backfilled=after_backfill > before_noise,
    )

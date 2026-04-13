# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
# Licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)
"""Shared utilities for building CAPA reproduction inputs."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Sequence, TypeVar

import numpy as np
import torch
from PIL import Image

from ..utils.logging import get_local_logger

logger = get_local_logger(__name__)

T = TypeVar("T")
FRAME_PATTERN = re.compile(r"frame-(\d+)")
REPO_ROOT = Path(__file__).resolve().parents[2]


def _path_from_env(env_var: str, fallback: Path) -> Path:
    raw = os.environ.get(env_var)
    path = Path(raw).expanduser() if raw else fallback
    return path.resolve()


def default_7scenes_root() -> Path:
    return _path_from_env("CAPA_7SCENES_ROOT", Path.home() / "data" / "7scenes")


def default_ibims_root() -> Path:
    return _path_from_env("CAPA_IBIMS_ROOT", Path.home() / "data" / "iBims")


def default_scannet_root() -> Path:
    return _path_from_env("CAPA_SCANNET_ROOT", Path.home() / "data" / "ScanNet" / "scans_test")


def default_repro_input_root() -> Path:
    return _path_from_env("CAPA_REPRO_INPUT_ROOT", REPO_ROOT / "input" / "repro")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def frame_index_from_name(name: str) -> int:
    match = FRAME_PATTERN.search(name)
    if match is None:
        raise ValueError(f"Cannot parse frame index from: {name}")
    return int(match.group(1))


def uniform_sample_sequence(items: Sequence[T], num_samples: int) -> list[T]:
    if num_samples <= 0:
        return []
    if len(items) <= num_samples:
        return list(items)
    sampled_indices = np.linspace(0, len(items) - 1, num=num_samples, dtype=np.int32)
    return [items[int(index)] for index in sampled_indices.tolist()]


def load_rgb(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def load_png_depth(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path))


def load_binary_mask(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path)) > 0


def scale_intrinsics(
    intrinsics: np.ndarray,
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> np.ndarray:
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    scaled = np.asarray(intrinsics, dtype=np.float32).copy()
    scaled[0, 0] *= dst_w / float(src_w)
    scaled[1, 1] *= dst_h / float(src_h)
    scaled[0, 2] *= dst_w / float(src_w)
    scaled[1, 2] *= dst_h / float(src_h)
    return scaled


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def merge_manifest_rows(
    existing_rows: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
    *,
    key: str = "item_id",
) -> list[dict[str, Any]]:
    merged = {row[key]: row for row in existing_rows}
    for row in new_rows:
        merged[row[key]] = row
    return [merged[item_id] for item_id in sorted(merged)]


def to_rgb_tensor(rgb_hwc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.array(rgb_hwc, copy=True)).permute(2, 0, 1).float() / 255.0


def save_repro_sample(
    path: str | Path,
    *,
    rgb_frames: list[np.ndarray],
    depth_gt_frames: list[np.ndarray],
    depth_condition_frames: list[np.ndarray],
    mask_condition_frames: list[np.ndarray],
) -> None:
    path = Path(path)
    ensure_dir(path.parent)

    rgb_nv3hw = torch.stack([to_rgb_tensor(rgb) for rgb in rgb_frames], dim=0)
    depth_gt_nvhw = torch.from_numpy(np.stack(depth_gt_frames, axis=0)).float()
    depth_condition_nvhw = torch.from_numpy(np.stack(depth_condition_frames, axis=0)).float()
    mask_condition_nvhw = torch.from_numpy(np.stack(mask_condition_frames, axis=0)).bool()

    torch.save(
        {
            "rgb_nv3hw": rgb_nv3hw,
            "depth_gt_nvhw": depth_gt_nvhw,
            "depth_condition_nvhw": depth_condition_nvhw,
            "mask_condition_nvhw": mask_condition_nvhw,
        },
        path,
    )


def format_noise_suffix(noise_probability: float) -> str:
    return f"noise_{int(round(noise_probability * 100.0))}pct"


def condition_folder_name(
    dataset_prefix: str,
    condition_mode: str,
    noise_probability: float,
) -> str:
    if condition_mode == "sfm":
        return f"{dataset_prefix}_sfm"
    if condition_mode == "sift":
        return f"{dataset_prefix}_sift_{format_noise_suffix(noise_probability)}"
    if condition_mode == "random100":
        return f"{dataset_prefix}_random100_{format_noise_suffix(noise_probability)}"
    if condition_mode == "limited_range_3m":
        return f"{dataset_prefix}_max-depth-3m_{format_noise_suffix(noise_probability)}"
    if condition_mode == "limited_range_5m":
        return f"{dataset_prefix}_max-depth-5m_{format_noise_suffix(noise_probability)}"
    raise ValueError(f"Unsupported condition mode: {condition_mode}")


def load_summary_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))

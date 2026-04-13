# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
# Licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)
"""Prepare ScanNet inputs for CAPA reproduction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

from .common import (
    condition_folder_name,
    default_scannet_root,
    ensure_dir,
    frame_index_from_name,
    load_png_depth,
    load_rgb,
    make_rng,
    merge_manifest_rows,
    read_jsonl,
    save_repro_sample,
    scale_intrinsics,
    uniform_sample_sequence,
    write_json,
    write_jsonl,
)
from .conditions import (
    dense_mask_to_xy,
    detect_sift_xy,
    finalize_sparse_condition,
    sample_random_xy,
    xy_to_depth_values,
)
from ..utils.logging import get_local_logger

logger = get_local_logger(__name__)

DEFAULT_CONDITION_MODES = ("sift", "random100", "limited_range_3m")
SCANNET_DEPTH_SCALE = 1000.0
SCANNET_INVALID_UPPER_MM = 65535
TARGET_SIZE = (640, 480)


def list_scene_dirs(data_root: Path) -> list[Path]:
    return sorted(path for path in data_root.iterdir() if path.is_dir())


def load_intrinsic_matrix(path: Path) -> np.ndarray:
    matrix = np.loadtxt(path, dtype=np.float32)
    if matrix.shape == (4, 4):
        matrix = matrix[:3, :3]
    return matrix.astype(np.float32)


def _frame_stem(frame_index: int) -> str:
    return f"frame-{frame_index:06d}"


def _has_full_protocol_frames(scene_dir: Path, max_frames_considered: int) -> bool:
    sensor_dir = scene_dir / "sensor_data"
    for frame_index in range(max_frames_considered):
        stem = _frame_stem(frame_index)
        required = [
            sensor_dir / f"{stem}.color.jpg",
            sensor_dir / f"{stem}.depth.png",
            sensor_dir / f"{stem}.pose.txt",
        ]
        if not all(path.exists() for path in required):
            return False
    return True


def _downsample_rgb_to_depth_grid(path: Path) -> np.ndarray:
    rgb = Image.open(path).convert("RGB")
    rgb = rgb.resize(TARGET_SIZE, resample=Image.Resampling.BICUBIC)
    return np.asarray(rgb)


def _load_valid_depth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    depth_raw = load_png_depth(path)
    valid_mask = (depth_raw > 0) & (depth_raw < SCANNET_INVALID_UPPER_MM)
    depth_m = depth_raw.astype(np.float32) / SCANNET_DEPTH_SCALE
    depth_m[~valid_mask] = 0.0
    return depth_m, valid_mask


def make_condition(
    mode: str,
    *,
    rgb: np.ndarray,
    gt_depth_m: np.ndarray,
    valid_mask: np.ndarray,
    rng: np.random.Generator,
    noise_probability: float,
):
    if mode == "random100":
        xy = sample_random_xy(valid_mask, 100, rng)
        depth_values = xy_to_depth_values(gt_depth_m, xy)
    elif mode == "limited_range_3m":
        xy, depth_values = dense_mask_to_xy(gt_depth_m, valid_mask & (gt_depth_m < 3.0))
    elif mode == "sift":
        xy = detect_sift_xy(rgb)
        if xy.size:
            xy = xy[valid_mask[xy[:, 1], xy[:, 0]]]
        depth_values = xy_to_depth_values(gt_depth_m, xy)
    else:
        raise ValueError(f"Unsupported ScanNet condition mode: {mode}")

    return finalize_sparse_condition(
        xy,
        depth_values,
        gt_depth_m=gt_depth_m,
        valid_mask=valid_mask,
        rng=rng,
        noise_probability=noise_probability,
        apply_noise=True,
        min_points=5,
    )


def _load_existing_manifests(
    output_root: Path,
    condition_modes: tuple[str, ...],
    noise_probability: float,
) -> dict[str, list[dict[str, Any]]]:
    manifests: dict[str, list[dict[str, Any]]] = {}
    for mode in condition_modes:
        folder = output_root / condition_folder_name("scannet", mode, noise_probability)
        manifests[mode] = read_jsonl(folder / "manifest.jsonl")
    return manifests


def prepare_scannet(args) -> dict[str, Any]:
    data_root = Path(args.scannet_root or default_scannet_root()).resolve()
    output_root = Path(args.output_root).resolve()
    condition_modes = tuple(args.condition_modes or DEFAULT_CONDITION_MODES)
    existing_manifests = _load_existing_manifests(output_root, condition_modes, args.noise_probability)
    new_rows: dict[str, list[dict[str, Any]]] = {mode: [] for mode in condition_modes}
    written_count = {mode: 0 for mode in condition_modes}
    skipped_existing = {mode: 0 for mode in condition_modes}
    skipped_incomplete = {mode: 0 for mode in condition_modes}

    scene_dirs = list_scene_dirs(data_root)
    if args.scene_filter:
        allowed = {scene.lower() for scene in args.scene_filter}
        scene_dirs = [scene_dir for scene_dir in scene_dirs if scene_dir.name.lower() in allowed]
    if args.limit_scenes is not None:
        scene_dirs = scene_dirs[: args.limit_scenes]

    for scene_index, scene_dir in enumerate(tqdm(scene_dirs, desc="scannet")):
        if not _has_full_protocol_frames(scene_dir, args.max_frames_considered):
            for mode in condition_modes:
                skipped_incomplete[mode] += 1
            logger.warning(
                "Skipping ScanNet scene %s: missing files within the first %d frames",
                scene_dir.name,
                args.max_frames_considered,
            )
            continue

        frame_names = [_frame_stem(frame_index) for frame_index in range(args.max_frames_considered)]
        sampled_frame_names = uniform_sample_sequence(frame_names, args.num_sampled_frames)
        sensor_dir = scene_dir / "sensor_data"

        color_intrinsics = load_intrinsic_matrix(scene_dir / "intrinsic" / "intrinsic_color.txt")
        scaled_intrinsics = scale_intrinsics(color_intrinsics, src_size=(1296, 968), dst_size=TARGET_SIZE)

        rgb_frames: list[np.ndarray] = []
        gt_depth_frames: list[np.ndarray] = []
        condition_payloads = {
            mode: {
                "depth": [],
                "mask": [],
                "stats": [],
            }
            for mode in condition_modes
        }

        for frame_position, stem in enumerate(sampled_frame_names):
            rgb = _downsample_rgb_to_depth_grid(sensor_dir / f"{stem}.color.jpg")
            gt_depth_m, valid_mask = _load_valid_depth(sensor_dir / f"{stem}.depth.png")

            rgb_frames.append(rgb)
            gt_depth_frames.append(gt_depth_m)

            for mode_index, mode in enumerate(condition_modes):
                rng = make_rng(args.seed + scene_index * 100000 + frame_position * 100 + mode_index)
                condition = make_condition(
                    mode,
                    rgb=rgb,
                    gt_depth_m=gt_depth_m,
                    valid_mask=valid_mask,
                    rng=rng,
                    noise_probability=args.noise_probability,
                )
                condition_payloads[mode]["depth"].append(condition.sparse_depth)
                condition_payloads[mode]["mask"].append(condition.sparse_mask)
                condition_payloads[mode]["stats"].append(condition)

        item_id = scene_dir.name
        for mode in condition_modes:
            folder = output_root / condition_folder_name("scannet", mode, args.noise_probability)
            output_path = folder / f"{item_id}.pt"
            if args.resume and output_path.exists():
                skipped_existing[mode] += 1
                continue
            save_repro_sample(
                output_path,
                rgb_frames=rgb_frames,
                depth_gt_frames=gt_depth_frames,
                depth_condition_frames=condition_payloads[mode]["depth"],
                mask_condition_frames=condition_payloads[mode]["mask"],
            )
            stats = condition_payloads[mode]["stats"]
            new_rows[mode].append(
                {
                    "item_id": item_id,
                    "dataset": "scannet",
                    "condition_mode": mode,
                    "num_frames": len(sampled_frame_names),
                    "selected_frames": sampled_frame_names,
                    "noise_probability": args.noise_probability,
                    "noise_enabled": True,
                    "output_path": str(output_path),
                    "target_size": list(TARGET_SIZE),
                    "scaled_intrinsics": scaled_intrinsics.tolist(),
                    "num_points_before_noise_mean": float(
                        np.mean([item.num_points_before_noise for item in stats])
                    ),
                    "num_points_after_backfill_mean": float(
                        np.mean([item.num_points_after_backfill for item in stats])
                    ),
                    "num_points_after_noise_mean": float(
                        np.mean([item.num_points_after_noise for item in stats])
                    ),
                    "noise_applied_any": any(item.noise_applied for item in stats),
                    "backfilled_any": any(item.backfilled for item in stats),
                }
            )
            written_count[mode] += 1

    summaries: dict[str, Any] = {}
    for mode in condition_modes:
        folder = ensure_dir(output_root / condition_folder_name("scannet", mode, args.noise_probability))
        merged_rows = merge_manifest_rows(existing_manifests[mode], new_rows[mode])
        write_jsonl(folder / "manifest.jsonl", merged_rows)
        summary = {
            "dataset": "scannet",
            "condition_mode": mode,
            "input_protocol": "paper_300_to_100",
            "max_frames_considered": args.max_frames_considered,
            "num_sampled_frames": args.num_sampled_frames,
            "noise_probability": args.noise_probability,
            "target_size": list(TARGET_SIZE),
            "num_items": len(merged_rows),
            "written_this_run": written_count[mode],
            "skipped_existing_this_run": skipped_existing[mode],
            "skipped_incomplete_this_run": skipped_incomplete[mode],
            "item_ids": [row["item_id"] for row in merged_rows],
        }
        write_json(folder / "summary.json", summary)
        summaries[mode] = summary
    return summaries

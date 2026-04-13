# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
# Licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)
"""Prepare iBims inputs for CAPA reproduction."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
from scipy import io as scipy_io
from tqdm import tqdm

from .common import (
    condition_folder_name,
    default_ibims_root,
    ensure_dir,
    load_binary_mask,
    load_png_depth,
    load_rgb,
    make_rng,
    merge_manifest_rows,
    read_jsonl,
    save_repro_sample,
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

DEFAULT_CONDITION_MODES = ("sift", "random100", "limited_range_5m")
IBIMS_DEPTH_SCALE = 1000.0
IBIMS_INVALID_UPPER_MM = 65535
IBIMS_MODE_SEED_OFFSETS = {
    "sift": 0,
    "random100": 5_000,
    "limited_range_5m": 10_000,
}


def load_sample_names(data_root: Path) -> list[str]:
    imagelist = data_root / "imagelist.txt"
    if not imagelist.exists():
        imagelist = data_root / "ibims1_core_raw" / "imagelist.txt"
    return [line.strip() for line in imagelist.read_text().splitlines() if line.strip()]


def load_mat_record(path_or_bytes: Path | bytes) -> np.ndarray:
    if isinstance(path_or_bytes, Path):
        payload = scipy_io.loadmat(path_or_bytes)
    else:
        payload = scipy_io.loadmat(BytesIO(path_or_bytes))
    return payload["data"]


def unpack_mat_record(record: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = np.asarray(record["rgb"][0][0], dtype=np.uint8)
    depth_m = np.asarray(record["depth"][0][0], dtype=np.float32)
    valid_mask = np.isfinite(depth_m) & (depth_m > 0.0)
    valid_mask &= np.asarray(record["mask_invalid"][0][0]) > 0
    valid_mask &= np.asarray(record["mask_transp"][0][0]) > 0
    return rgb, depth_m, valid_mask


def load_ibims_from_mat(data_root: Path, sample_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    extracted_root = data_root / "ibims1_core_mat"
    extracted_path = extracted_root / f"{sample_name}.mat"
    if extracted_path.exists():
        return unpack_mat_record(load_mat_record(extracted_path))

    archive_path = data_root / "ibims1_core_mat.zip"
    if archive_path.exists():
        with ZipFile(archive_path) as archive:
            member = f"ibims1_core_mat/{sample_name}.mat"
            try:
                return unpack_mat_record(load_mat_record(archive.read(member)))
            except KeyError:
                return None
    return None


def convert_ibims_depth_to_meters(depth_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid_mask = (depth_raw > 0) & (depth_raw < IBIMS_INVALID_UPPER_MM)
    depth_m = depth_raw.astype(np.float32) / IBIMS_DEPTH_SCALE
    depth_m[~valid_mask] = 0.0
    return depth_m, valid_mask


def load_ibims_gt_mask(data_root: Path, sample_name: str, shape: tuple[int, int]) -> np.ndarray:
    mask = np.ones(shape, dtype=bool)
    for mask_dir in ("mask_invalid", "mask_transp", "mask_missing"):
        mask_path = data_root / mask_dir / f"{sample_name}.png"
        if mask_path.exists():
            mask &= load_binary_mask(mask_path)
    return mask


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
    elif mode == "limited_range_5m":
        xy, depth_values = dense_mask_to_xy(gt_depth_m, valid_mask & (gt_depth_m < 5.0))
    elif mode == "sift":
        xy = detect_sift_xy(rgb)
        if xy.size:
            xy = xy[valid_mask[xy[:, 1], xy[:, 0]]]
        depth_values = xy_to_depth_values(gt_depth_m, xy)
    else:
        raise ValueError(f"Unsupported iBims condition mode: {mode}")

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


def seed_for_sample_condition(base_seed: int, sample_index: int, mode: str) -> int:
    return base_seed + IBIMS_MODE_SEED_OFFSETS[mode] + sample_index


def _load_existing_manifests(
    output_root: Path,
    condition_modes: tuple[str, ...],
    noise_probability: float,
) -> dict[str, list[dict[str, Any]]]:
    manifests: dict[str, list[dict[str, Any]]] = {}
    for mode in condition_modes:
        folder = output_root / condition_folder_name("ibims1", mode, noise_probability)
        manifests[mode] = read_jsonl(folder / "manifest.jsonl")
    return manifests


def prepare_ibims(args) -> dict[str, Any]:
    data_root = Path(args.ibims_root or default_ibims_root()).resolve()
    output_root = Path(args.output_root).resolve()
    condition_modes = tuple(args.condition_modes or DEFAULT_CONDITION_MODES)
    existing_manifests = _load_existing_manifests(output_root, condition_modes, args.noise_probability)
    new_rows: dict[str, list[dict[str, Any]]] = {mode: [] for mode in condition_modes}
    written_count = {mode: 0 for mode in condition_modes}
    skipped_existing = {mode: 0 for mode in condition_modes}

    sample_names = load_sample_names(data_root)
    if args.sample_filter:
        allowed = {sample.lower() for sample in args.sample_filter}
        sample_names = [sample for sample in sample_names if sample.lower() in allowed]
    if args.limit_samples is not None:
        sample_names = sample_names[: args.limit_samples]

    raw_root = data_root / "ibims1_core_raw"
    for sample_index, sample_name in enumerate(tqdm(sample_names, desc="ibims")):
        mat_sample = load_ibims_from_mat(data_root, sample_name)
        if mat_sample is not None:
            rgb, gt_depth_m, valid_mask = mat_sample
            gt_source = "mat"
            gt_depth_m = gt_depth_m.copy()
            gt_depth_m[~valid_mask] = 0.0
        else:
            rgb = load_rgb(raw_root / "rgb" / f"{sample_name}.png")
            gt_depth_raw = load_png_depth(raw_root / "depth" / f"{sample_name}.png")
            gt_depth_m, raw_valid_mask = convert_ibims_depth_to_meters(gt_depth_raw)
            gt_mask = load_ibims_gt_mask(raw_root, sample_name, gt_depth_raw.shape)
            valid_mask = raw_valid_mask & gt_mask
            gt_depth_m = gt_depth_m.copy()
            gt_depth_m[~valid_mask] = 0.0
            gt_source = "raw_png"

        for mode in condition_modes:
            folder = output_root / condition_folder_name("ibims1", mode, args.noise_probability)
            output_path = folder / f"{sample_name}.pt"
            if args.resume and output_path.exists():
                skipped_existing[mode] += 1
                continue

            rng = make_rng(seed_for_sample_condition(args.seed, sample_index, mode))
            condition = make_condition(
                mode,
                rgb=rgb,
                gt_depth_m=gt_depth_m,
                valid_mask=valid_mask,
                rng=rng,
                noise_probability=args.noise_probability,
            )
            save_repro_sample(
                output_path,
                rgb_frames=[rgb],
                depth_gt_frames=[gt_depth_m],
                depth_condition_frames=[condition.sparse_depth],
                mask_condition_frames=[condition.sparse_mask],
            )
            new_rows[mode].append(
                {
                    "item_id": sample_name,
                    "dataset": "ibims",
                    "condition_mode": mode,
                    "num_frames": 1,
                    "noise_probability": args.noise_probability,
                    "noise_enabled": True,
                    "gt_source": gt_source,
                    "output_path": str(output_path),
                    "num_points_before_noise": condition.num_points_before_noise,
                    "num_points_after_backfill": condition.num_points_after_backfill,
                    "num_points_after_noise": condition.num_points_after_noise,
                    "noise_applied": condition.noise_applied,
                    "backfilled": condition.backfilled,
                }
            )
            written_count[mode] += 1

    summaries: dict[str, Any] = {}
    for mode in condition_modes:
        folder = ensure_dir(output_root / condition_folder_name("ibims1", mode, args.noise_probability))
        merged_rows = merge_manifest_rows(existing_manifests[mode], new_rows[mode])
        write_jsonl(folder / "manifest.jsonl", merged_rows)
        summary = {
            "dataset": "ibims",
            "condition_mode": mode,
            "noise_probability": args.noise_probability,
            "num_items": len(merged_rows),
            "written_this_run": written_count[mode],
            "skipped_existing_this_run": skipped_existing[mode],
            "item_ids": [row["item_id"] for row in merged_rows],
        }
        write_json(folder / "summary.json", summary)
        summaries[mode] = summary
    return summaries

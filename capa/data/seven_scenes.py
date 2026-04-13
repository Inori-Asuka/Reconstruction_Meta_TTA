# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
# Licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)
"""Prepare 7-Scenes inputs for CAPA reproduction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from .colmap_io import read_cameras_binary, read_images_binary, read_points3d_binary
from .common import (
    condition_folder_name,
    default_7scenes_root,
    ensure_dir,
    frame_index_from_name,
    load_png_depth,
    load_rgb,
    make_rng,
    merge_manifest_rows,
    read_jsonl,
    save_repro_sample,
    uniform_sample_sequence,
    write_json,
    write_jsonl,
)
from .conditions import (
    ConditionResult,
    dense_mask_to_xy,
    finalize_sparse_condition,
    sample_random_xy,
    xy_to_depth_values,
)
from ..utils.logging import get_local_logger

logger = get_local_logger(__name__)

DEFAULT_CONDITION_MODES = ("sfm", "random100", "limited_range_3m")
SCENE_NAMES = ("chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs")
SCENE_FOCAL_LENGTH = 525.0
SCENE_CENTER_X = 320.0
SCENE_CENTER_Y = 240.0
SCENE_IR_FOCAL_LENGTH = 585.0
SCENE_IR_CENTER_X = 320.0
SCENE_IR_CENTER_Y = 240.0
SEVEN_SCENES_DEPTH_SCALE = 1000.0
SEVEN_SCENES_INVALID_UPPER_MM = 65535
SFM_ABS_REL_THRESHOLD = 0.1
SFM_ABS_ERR_THRESHOLD = 0.1
SFM_POINT_DISTANCE_THRESHOLD = 0.1
SFM_MIN_POINTS = 10
EPS = 1e-8

# Copied from the author-provided 7-scenes preparation script.
DEPTH_TO_RGB_TRANSFORM = np.array(
    [
        [9.9996518012567637e-01, 2.6765126468950343e-03, -7.9041012313000904e-03, -2.5558943178152542e-02],
        [-2.7409311281316700e-03, 9.9996302803027592e-01, -8.1504520778013286e-03, 1.0109636268061706e-04],
        [7.8819942130445332e-03, 8.1718328771890631e-03, 9.9993554558014031e-01, 2.0318321729487039e-03],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class SequenceItem:
    scene: str
    sequence: str


@dataclass(frozen=True)
class ColmapModel:
    cameras: dict
    images: dict
    points3d: dict
    error_threshold: float


def build_intrinsics() -> np.ndarray:
    matrix = np.eye(3, dtype=np.float32)
    matrix[0, 0] = SCENE_FOCAL_LENGTH
    matrix[1, 1] = SCENE_FOCAL_LENGTH
    matrix[0, 2] = SCENE_CENTER_X
    matrix[1, 2] = SCENE_CENTER_Y
    return matrix


def build_ir_intrinsics() -> np.ndarray:
    matrix = np.eye(3, dtype=np.float32)
    matrix[0, 0] = SCENE_IR_FOCAL_LENGTH
    matrix[1, 1] = SCENE_IR_FOCAL_LENGTH
    matrix[0, 2] = SCENE_IR_CENTER_X
    matrix[1, 2] = SCENE_IR_CENTER_Y
    return matrix


def parse_test_sequences(scene_dir: Path) -> list[str]:
    split_file = scene_dir / "TestSplit.txt"
    sequence_names: list[str] = []
    for line in split_file.read_text().splitlines():
        line = line.strip()
        if line:
            sequence_names.append(f"seq-{int(line.replace('sequence', '')):02d}")
    return sequence_names


def iter_test_sequences(
    data_root: Path,
    *,
    scene_filter: tuple[str, ...] | None = None,
    sequence_filter: tuple[str, ...] | None = None,
    limit_sequences: int | None = None,
) -> list[SequenceItem]:
    scene_names = list(scene_filter) if scene_filter else list(SCENE_NAMES)
    normalized_sequences = None if sequence_filter is None else {item.lower() for item in sequence_filter}

    items: list[SequenceItem] = []
    for scene in scene_names:
        scene_dir = data_root / scene
        for sequence in parse_test_sequences(scene_dir):
            if normalized_sequences is not None and sequence.lower() not in normalized_sequences:
                continue
            items.append(SequenceItem(scene=scene, sequence=sequence))
    if limit_sequences is not None:
        items = items[:limit_sequences]
    return items


def list_sequence_frames(sequence_dir: Path) -> list[str]:
    frames = sorted(
        (path.name for path in sequence_dir.glob("frame-*.color.png")),
        key=frame_index_from_name,
    )
    return frames


def transform_points_3d(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"expected points [N,3], got {points.shape}")
    homogeneous = np.concatenate(
        [points.astype(np.float32, copy=False), np.ones((points.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    transformed = (transform @ homogeneous.T).T
    return transformed[:, :3] / transformed[:, 3:].clip(min=EPS)


def unproject_depth_to_camera(depth_m: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    height, width = depth_m.shape
    ys, xs = np.indices((height, width), dtype=np.float32)
    zs = depth_m.astype(np.float32)
    return np.stack(
        [
            (xs - intrinsics[0, 2]) * zs / intrinsics[0, 0],
            (ys - intrinsics[1, 2]) * zs / intrinsics[1, 1],
            zs,
        ],
        axis=-1,
    ).astype(np.float32)


def register_depth_to_rgb(depth_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw_mask = (depth_raw > 0) & (depth_raw < SEVEN_SCENES_INVALID_UPPER_MM)
    if not np.any(raw_mask):
        empty = np.zeros_like(depth_raw, dtype=np.float32)
        return empty, np.zeros_like(depth_raw, dtype=bool)

    depth_m = depth_raw.astype(np.float32) / SEVEN_SCENES_DEPTH_SCALE
    height, width = depth_raw.shape
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    pixels = np.stack([xs, ys, np.ones_like(xs)], axis=-1)
    pixels_masked = pixels[raw_mask]
    depth_masked = depth_m[raw_mask].reshape(-1, 1)

    ir_intrinsics_inv = np.linalg.inv(build_ir_intrinsics())
    rgb_intrinsics = build_intrinsics()
    xyz_ir = (ir_intrinsics_inv @ pixels_masked.T).T * depth_masked
    xyz_rgb = transform_points_3d(xyz_ir, DEPTH_TO_RGB_TRANSFORM)

    projected = xyz_rgb / xyz_rgb[:, 2:].clip(min=EPS)
    uv = (rgb_intrinsics @ projected.T).T[:, :2]
    x = np.round(uv[:, 0]).astype(np.int32)
    y = np.round(uv[:, 1]).astype(np.int32)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height) & (xyz_rgb[:, 2] > 0.0)

    registered = np.zeros((height, width), dtype=np.float32)
    if np.any(inside):
        registered[y[inside], x[inside]] = xyz_rgb[inside, 2].astype(np.float32, copy=False)
    valid_mask = registered > 0.0
    return registered, valid_mask


def load_registered_depth(sequence_dir: Path, stem: str) -> tuple[np.ndarray, np.ndarray]:
    raw_depth = load_png_depth(sequence_dir / f"{stem}.depth.png")
    return register_depth_to_rgb(raw_depth)


def load_colmap_model(data_root: Path, scene: str) -> ColmapModel:
    model_root = data_root / "7scenes_colmap" / "7scenes_reference_models" / scene / "sfm_gt"
    cameras = read_cameras_binary(str(model_root / "cameras.bin"))
    images = read_images_binary(str(model_root / "images.bin"))
    points3d = read_points3d_binary(str(model_root / "points3D.bin"))
    errors = np.array([point.error for point in points3d.values()], dtype=np.float32)
    threshold = float(np.percentile(errors, 75.0)) if errors.size else 0.0
    return ColmapModel(cameras=cameras, images=images, points3d=points3d, error_threshold=threshold)


def project_colmap_sfm(
    frame_key: str,
    *,
    model: ColmapModel,
    gt_depth_m: np.ndarray,
    valid_mask: np.ndarray,
    gt_intrinsics: np.ndarray,
    gt_camera_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    matching = None
    for image in model.images.values():
        if image.name == frame_key:
            matching = image
            break
    sparse_depth = np.zeros_like(gt_depth_m, dtype=np.float32)
    sparse_mask = np.zeros_like(valid_mask, dtype=bool)
    if matching is None:
        return sparse_depth, sparse_mask

    rotation = matching.qvec2rotmat().astype(np.float32)
    translation = matching.tvec.astype(np.float32)
    height, width = gt_depth_m.shape

    xy_points: list[np.ndarray] = []
    xyz_points: list[np.ndarray] = []
    for xy, point_id in zip(matching.xys, matching.point3D_ids, strict=True):
        if point_id < 0:
            continue
        point = model.points3d.get(int(point_id))
        if point is None or point.error > model.error_threshold:
            continue
        xy_points.append(np.asarray(xy, dtype=np.float32))
        xyz_points.append(point.xyz.astype(np.float32))
    if not xyz_points:
        return sparse_depth, sparse_mask

    xy_img = np.stack(xy_points, axis=0)
    xyz_world = np.stack(xyz_points, axis=0)
    camera_xyz = (rotation @ xyz_world.T).T + translation.reshape(1, 3)
    z_cam = np.clip(camera_xyz[:, 2], a_min=0.0, a_max=None)

    xy_img = np.round(xy_img).astype(np.int32)
    xy_img[:, 0] = np.clip(xy_img[:, 0], 0, width - 1)
    xy_img[:, 1] = np.clip(xy_img[:, 1], 0, height - 1)
    x_coords = xy_img[:, 0]
    y_coords = xy_img[:, 1]
    sparse_depth[y_coords, x_coords] = z_cam
    sparse_mask[y_coords, x_coords] = True
    sparse_mask &= sparse_depth > 0.0

    candidate_mask = sparse_mask & valid_mask
    if not np.any(candidate_mask):
        sparse_depth.fill(0.0)
        sparse_mask.fill(False)
        return sparse_depth, sparse_mask

    abs_rel_err = np.abs(sparse_depth - gt_depth_m) / (gt_depth_m + EPS)
    candidate_mask &= abs_rel_err < SFM_ABS_REL_THRESHOLD

    abs_err = np.abs(sparse_depth - gt_depth_m)
    candidate_mask &= abs_err < SFM_ABS_ERR_THRESHOLD

    sfm_camera_xyz = unproject_depth_to_camera(sparse_depth, gt_intrinsics)
    xyz_error = np.linalg.norm(sfm_camera_xyz - gt_camera_points, axis=-1)
    candidate_mask &= xyz_error < SFM_POINT_DISTANCE_THRESHOLD

    sparse_mask = candidate_mask
    sparse_depth[~sparse_mask] = 0.0
    return sparse_depth, sparse_mask


def make_condition(
    mode: str,
    *,
    rgb: np.ndarray,
    gt_depth_m: np.ndarray,
    valid_mask: np.ndarray,
    rng: np.random.Generator,
    noise_probability: float,
    frame_key: str,
    colmap_model: ColmapModel | None,
    intrinsics: np.ndarray,
    gt_camera_points: np.ndarray,
) -> ConditionResult:
    if mode == "random100":
        xy = sample_random_xy(valid_mask, 100, rng)
        depth_values = xy_to_depth_values(gt_depth_m, xy)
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
    if mode == "limited_range_3m":
        xy, depth_values = dense_mask_to_xy(gt_depth_m, valid_mask & (gt_depth_m < 3.0))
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
    if mode == "sfm":
        if colmap_model is None:
            raise ValueError("COLMAP model is required for sfm mode")
        sparse_depth, sparse_mask = project_colmap_sfm(
            frame_key,
            model=colmap_model,
            gt_depth_m=gt_depth_m,
            valid_mask=valid_mask,
            gt_intrinsics=intrinsics,
            gt_camera_points=gt_camera_points,
        )
        xy, depth_values = dense_mask_to_xy(sparse_depth, sparse_mask)
        return finalize_sparse_condition(
            xy,
            depth_values,
            gt_depth_m=gt_depth_m,
            valid_mask=valid_mask,
            rng=rng,
            noise_probability=noise_probability,
            apply_noise=False,
            min_points=SFM_MIN_POINTS,
        )
    raise ValueError(f"Unsupported 7-Scenes condition mode: {mode}")


def _load_existing_manifests(
    output_root: Path,
    condition_modes: tuple[str, ...],
    noise_probability: float,
) -> dict[str, list[dict[str, Any]]]:
    manifests: dict[str, list[dict[str, Any]]] = {}
    for mode in condition_modes:
        folder = output_root / condition_folder_name("7scenes", mode, noise_probability)
        manifests[mode] = read_jsonl(folder / "manifest.jsonl")
    return manifests


def prepare_7scenes(args) -> dict[str, Any]:
    data_root = Path(args.seven_scenes_root or default_7scenes_root()).resolve()
    output_root = Path(args.output_root).resolve()
    condition_modes = tuple(args.condition_modes or DEFAULT_CONDITION_MODES)
    existing_manifests = _load_existing_manifests(output_root, condition_modes, args.noise_probability)
    new_rows: dict[str, list[dict[str, Any]]] = {mode: [] for mode in condition_modes}
    written_count = {mode: 0 for mode in condition_modes}
    skipped_existing = {mode: 0 for mode in condition_modes}

    items = iter_test_sequences(
        data_root,
        scene_filter=tuple(args.scene_filter) if args.scene_filter else None,
        sequence_filter=tuple(args.sequence_filter) if args.sequence_filter else None,
        limit_sequences=args.limit_sequences,
    )
    intrinsics = build_intrinsics()
    colmap_cache: dict[str, ColmapModel] = {}

    for sequence_index, item in enumerate(tqdm(items, desc="7scenes")):
        sequence_dir = data_root / item.scene / item.sequence
        available_frames = list_sequence_frames(sequence_dir)
        candidate_frames = available_frames[: args.max_frames_considered]
        if len(candidate_frames) < args.max_frames_considered:
            logger.warning(
                "Skipping 7-Scenes sequence %s/%s: only %d frames under the %d-frame protocol",
                item.scene,
                item.sequence,
                len(candidate_frames),
                args.max_frames_considered,
            )
            continue
        sampled_frames = uniform_sample_sequence(candidate_frames, args.num_sampled_frames)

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

        colmap_model = None
        if "sfm" in condition_modes:
            colmap_model = colmap_cache.get(item.scene)
            if colmap_model is None:
                colmap_model = load_colmap_model(data_root, item.scene)
                colmap_cache[item.scene] = colmap_model

        for frame_position, color_name in enumerate(sampled_frames):
            stem = color_name.replace(".color.png", "")
            frame_key = f"{item.sequence}/{color_name}"
            rgb = load_rgb(sequence_dir / color_name)
            gt_depth_m, valid_mask = load_registered_depth(sequence_dir, stem)
            gt_depth_m = np.where(valid_mask, gt_depth_m, 0.0).astype(np.float32)
            gt_camera_points = unproject_depth_to_camera(gt_depth_m, intrinsics)

            rgb_frames.append(rgb)
            gt_depth_frames.append(gt_depth_m)

            for mode_index, mode in enumerate(condition_modes):
                rng = make_rng(args.seed + sequence_index * 100000 + frame_position * 100 + mode_index)
                condition = make_condition(
                    mode,
                    rgb=rgb,
                    gt_depth_m=gt_depth_m,
                    valid_mask=valid_mask,
                    rng=rng,
                    noise_probability=args.noise_probability,
                    frame_key=frame_key,
                    colmap_model=colmap_model,
                    intrinsics=intrinsics,
                    gt_camera_points=gt_camera_points,
                )
                condition_payloads[mode]["depth"].append(condition.sparse_depth)
                condition_payloads[mode]["mask"].append(condition.sparse_mask)
                condition_payloads[mode]["stats"].append(condition)

        item_id = f"{item.scene}_{item.sequence}"
        for mode in condition_modes:
            folder = output_root / condition_folder_name("7scenes", mode, args.noise_probability)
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
                    "dataset": "7scenes",
                    "condition_mode": mode,
                    "scene": item.scene,
                    "sequence": item.sequence,
                    "num_frames": len(sampled_frames),
                    "selected_frames": [name.replace(".color.png", "") for name in sampled_frames],
                    "noise_probability": args.noise_probability,
                    "noise_enabled": mode != "sfm",
                    "output_path": str(output_path),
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
        folder = ensure_dir(output_root / condition_folder_name("7scenes", mode, args.noise_probability))
        merged_rows = merge_manifest_rows(existing_manifests[mode], new_rows[mode])
        write_jsonl(folder / "manifest.jsonl", merged_rows)
        summary = {
            "dataset": "7scenes",
            "condition_mode": mode,
            "input_protocol": "paper_300_to_100",
            "max_frames_considered": args.max_frames_considered,
            "num_sampled_frames": args.num_sampled_frames,
            "noise_probability": args.noise_probability,
            "num_items": len(merged_rows),
            "written_this_run": written_count[mode],
            "skipped_existing_this_run": skipped_existing[mode],
            "item_ids": [row["item_id"] for row in merged_rows],
        }
        write_json(folder / "summary.json", summary)
        summaries[mode] = summary
    return summaries

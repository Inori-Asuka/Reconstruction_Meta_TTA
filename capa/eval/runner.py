# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
# Licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)
"""Batch evaluation runner for CAPA paper reproduction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm import tqdm

from ..protocol import CAPAProtocol
from ..utils.logging import get_local_logger
from ..utils.visualize import save_depth_vis, save_side_by_side_vis
from .aggregation import summarize_rows
from .common import ensure_dir, read_jsonl, write_csv, write_json, write_jsonl
from .metrics import compute_depth_metrics
from .temporal import RAFTFlowEstimator, compute_opw_sequence

logger = get_local_logger(__name__)

VIDEO_DATASETS = {"7scenes", "scannet"}


@dataclass(frozen=True)
class EvaluationItem:
    dataset: str
    condition_mode: str
    folder_name: str
    input_path: Path
    item_id: str
    input_rel_path: str


def _load_folder_summary(folder: Path) -> dict[str, Any] | None:
    summary_path = folder / "summary.json"
    if not summary_path.exists():
        return None
    return yaml.safe_load(summary_path.read_text(encoding="utf-8"))


def collect_input_items(
    input_root: Path,
    *,
    datasets: tuple[str, ...],
    condition_filters: tuple[str, ...] | None,
    limit_items: int | None,
) -> list[EvaluationItem]:
    items: list[EvaluationItem] = []
    normalized_conditions = None if condition_filters is None else {item.lower() for item in condition_filters}
    for folder in sorted(path for path in input_root.iterdir() if path.is_dir()):
        summary = _load_folder_summary(folder)
        if summary is None:
            continue
        dataset = str(summary.get("dataset"))
        condition_mode = str(summary.get("condition_mode"))
        if dataset not in datasets:
            continue
        if normalized_conditions is not None and condition_mode.lower() not in normalized_conditions:
            continue
        for pt_path in sorted(folder.glob("*.pt")):
            items.append(
                EvaluationItem(
                    dataset=dataset,
                    condition_mode=condition_mode,
                    folder_name=folder.name,
                    input_path=pt_path,
                    item_id=pt_path.stem,
                    input_rel_path=str(pt_path.relative_to(input_root)),
                )
            )
    if limit_items is not None:
        items = items[:limit_items]
    return items


def resolve_run_dir(
    output_root: Path,
    *,
    config_stem: str,
    run_name: str | None,
    resume: bool,
) -> Path:
    base_root = output_root / config_stem
    ensure_dir(base_root)
    if run_name is not None:
        run_dir = base_root / run_name
        ensure_dir(run_dir)
        return run_dir
    if resume:
        candidates = sorted(path for path in base_root.iterdir() if path.is_dir())
        if candidates:
            return candidates[-1]
    run_dir = base_root / datetime.now().strftime("%Y%m%d_%H%M%S")
    ensure_dir(run_dir)
    return run_dir


def _load_existing_rows(run_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return (
        read_jsonl(run_dir / "metrics_per_item.jsonl"),
        read_jsonl(run_dir / "metrics_per_sequence.jsonl"),
    )


def _save_prediction(
    run_dir: Path,
    item: EvaluationItem,
    depth_pred_nhw: torch.Tensor,
) -> Path:
    pred_dir = ensure_dir(run_dir / "pred" / item.folder_name)
    save_path = pred_dir / f"{item.item_id}_pred.pt"
    torch.save({"depth_pred_nhw": depth_pred_nhw.cpu()}, save_path)
    return save_path


def _save_visualizations(
    run_dir: Path,
    item: EvaluationItem,
    rgb_n3hw: torch.Tensor,
    depth_pred_nhw: torch.Tensor,
    *,
    fps: int,
    vmax: float | None,
) -> tuple[str | None, str | None]:
    vis_dir = ensure_dir(run_dir / "vis" / item.folder_name)
    depth_vis = save_depth_vis(
        depth_pred_nhw,
        str(vis_dir / f"{item.item_id}_depth"),
        fps=fps,
        vmin=0.0,
        vmax=vmax,
    )
    sbs_vis = save_side_by_side_vis(
        rgb_n3hw,
        depth_pred_nhw,
        str(vis_dir / f"{item.item_id}_sidebyside"),
        fps=fps,
        vmin=0.0,
        vmax=vmax,
    )
    return str(depth_vis), str(sbs_vis)


def _frame_metric_rows(
    item: EvaluationItem,
    depth_pred_nhw: torch.Tensor,
    depth_gt_nhw: torch.Tensor,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pred_np = depth_pred_nhw.detach().cpu().numpy()
    gt_np = depth_gt_nhw.detach().cpu().numpy()
    for frame_index in range(pred_np.shape[0]):
        valid_mask = gt_np[frame_index] > 0.0
        metrics = compute_depth_metrics(pred_np[frame_index], gt_np[frame_index], valid_mask)
        rows.append(
            {
                "item_key": item.input_rel_path,
                "dataset": item.dataset,
                "condition_mode": item.condition_mode,
                "item_id": item.item_id,
                "frame_index": frame_index,
                "num_frames": int(pred_np.shape[0]),
                "input_rel_path": item.input_rel_path,
                **metrics,
            }
        )
    return rows


def _sequence_metric_row(
    item: EvaluationItem,
    frame_rows: list[dict[str, Any]],
    *,
    opw_value: float | None,
) -> dict[str, Any]:
    return {
        "item_key": item.input_rel_path,
        "dataset": item.dataset,
        "condition_mode": item.condition_mode,
        "item_id": item.item_id,
        "num_frames": frame_rows[0]["num_frames"] if frame_rows else 0,
        "input_rel_path": item.input_rel_path,
        "abs_rel": float(sum(row["abs_rel"] for row in frame_rows) / len(frame_rows)) if frame_rows else float("nan"),
        "mae": float(sum(row["mae"] for row in frame_rows) / len(frame_rows)) if frame_rows else float("nan"),
        "rmse": float(sum(row["rmse"] for row in frame_rows) / len(frame_rows)) if frame_rows else float("nan"),
        "opw": float("nan") if opw_value is None else float(opw_value),
    }


def evaluate_repro_inputs(args) -> dict[str, Any]:
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    config_stem = Path(args.config).stem
    output_root = Path(args.output_root).resolve()
    run_dir = resolve_run_dir(
        output_root,
        config_stem=config_stem,
        run_name=args.run_name,
        resume=args.resume,
    )

    datasets = ("7scenes", "ibims", "scannet") if "all" in args.datasets else tuple(args.datasets)
    items = collect_input_items(
        Path(args.input_root).resolve(),
        datasets=datasets,
        condition_filters=tuple(args.condition_filters) if args.condition_filters else None,
        limit_items=args.limit_items,
    )

    existing_item_rows, existing_sequence_rows = _load_existing_rows(run_dir) if args.resume else ([], [])
    item_rows = list(existing_item_rows)
    sequence_rows = list(existing_sequence_rows)
    processed_keys = {row["item_key"] for row in item_rows if "item_key" in row}
    processed_keys.update(row["item_key"] for row in sequence_rows if "item_key" in row)

    device = torch.device(args.device)
    protocol = CAPAProtocol(config, device)
    flow_estimator = None
    if args.compute_opw:
        flow_estimator = RAFTFlowEstimator(device=device)

    processed_count = 0
    for item in tqdm(items, desc="evaluate"):
        if args.resume and item.input_rel_path in processed_keys:
            continue

        data = torch.load(item.input_path, weights_only=False, map_location="cpu")
        rgb_n3hw = data["rgb_nv3hw"]
        depth_gt_nhw = data["depth_gt_nvhw"]
        depth_condition_nhw = data["depth_condition_nvhw"]
        mask_condition_nhw = data["mask_condition_nvhw"]

        depth_pred_nhw = protocol.run(rgb_n3hw, depth_condition_nhw, mask_condition_nhw).detach().cpu()
        pred_path = _save_prediction(run_dir, item, depth_pred_nhw)

        vmax = None
        valid_gt = depth_gt_nhw[depth_gt_nhw > 0]
        if valid_gt.numel():
            vmax = float(valid_gt.max())

        depth_vis_path = None
        side_by_side_vis_path = None
        if args.save_vis:
            depth_vis_path, side_by_side_vis_path = _save_visualizations(
                run_dir,
                item,
                rgb_n3hw,
                depth_pred_nhw,
                fps=args.fps,
                vmax=vmax,
            )

        frame_rows = _frame_metric_rows(item, depth_pred_nhw, depth_gt_nhw)
        for row in frame_rows:
            row["pred_path"] = str(pred_path)
            if depth_vis_path is not None:
                row["depth_vis_path"] = depth_vis_path
            if side_by_side_vis_path is not None:
                row["side_by_side_vis_path"] = side_by_side_vis_path
        item_rows.extend(frame_rows)

        if item.dataset in VIDEO_DATASETS:
            opw_value = None
            if args.compute_opw and flow_estimator is not None:
                rgb_frames = (
                    (rgb_n3hw.permute(0, 2, 3, 1).cpu().numpy() * 255.0).clip(0, 255).astype("uint8")
                )
                opw_value = compute_opw_sequence(
                    pred_depth=depth_pred_nhw.numpy(),
                    rgb_frames=rgb_frames,
                    flow_estimator=flow_estimator,
                    beta=args.opw_beta,
                    pair_batch_size=args.opw_pair_batch_size,
                )
            sequence_row = _sequence_metric_row(item, frame_rows, opw_value=opw_value)
            sequence_row["pred_path"] = str(pred_path)
            if depth_vis_path is not None:
                sequence_row["depth_vis_path"] = depth_vis_path
            if side_by_side_vis_path is not None:
                sequence_row["side_by_side_vis_path"] = side_by_side_vis_path
            sequence_rows.append(sequence_row)

        processed_count += 1
        if device.type == "cuda":
            torch.cuda.empty_cache()

    depth_summary = summarize_rows(
        item_rows,
        ("abs_rel", "mae", "rmse"),
        ("dataset", "condition_mode"),
    )
    temporal_summary = summarize_rows(
        [row for row in sequence_rows if row.get("dataset") in VIDEO_DATASETS],
        ("opw",),
        ("dataset", "condition_mode"),
    )

    write_jsonl(run_dir / "metrics_per_item.jsonl", item_rows)
    write_jsonl(run_dir / "metrics_per_sequence.jsonl", sequence_rows)
    write_csv(run_dir / "summary_depth.csv", depth_summary)
    write_csv(run_dir / "summary_temporal.csv", temporal_summary)

    summary = {
        "run_dir": str(run_dir),
        "config_path": str(Path(args.config).resolve()),
        "config": config,
        "input_root": str(Path(args.input_root).resolve()),
        "datasets": list(datasets),
        "condition_filters": list(args.condition_filters or []),
        "device": args.device,
        "compute_opw": args.compute_opw,
        "processed_items_this_run": processed_count,
        "num_item_rows": len(item_rows),
        "num_sequence_rows": len(sequence_rows),
        "depth_summary": depth_summary,
        "temporal_summary": temporal_summary,
    }
    write_json(run_dir / "summary.json", summary)
    logger.info("Evaluation summary written to %s", run_dir)
    return summary

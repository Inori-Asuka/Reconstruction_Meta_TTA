# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
# Licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)
"""Prepare CAPA paper-reproduction inputs from raw datasets."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from capa.data import prepare_7scenes, prepare_ibims, prepare_scannet
from capa.data.common import (
    default_7scenes_root,
    default_ibims_root,
    default_repro_input_root,
    default_scannet_root,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare raw datasets into CAPA reproduction .pt inputs.")
    parser.add_argument(
        "--dataset",
        choices=("7scenes", "ibims", "scannet", "all"),
        required=True,
        help="Dataset to process.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=default_repro_input_root(),
        help="Directory for generated .pt inputs.",
    )
    parser.add_argument("--condition-modes", nargs="+", default=None, help="Subset of condition modes to generate.")
    parser.add_argument("--resume", action="store_true", help="Skip items whose output .pt already exists.")
    parser.add_argument("--seed", type=int, default=2024, help="Base RNG seed.")
    parser.add_argument(
        "--noise-probability",
        type=float,
        default=0.1,
        help="Probability of corrupting condition points, following the paper protocol.",
    )
    parser.add_argument(
        "--max-frames-considered",
        type=int,
        default=300,
        help="Maximum number of leading frames considered for video datasets.",
    )
    parser.add_argument(
        "--num-sampled-frames",
        type=int,
        default=100,
        help="Number of frames uniformly sampled per video sequence.",
    )
    parser.add_argument("--scene-filter", nargs="*", default=None, help="Optional scene names to keep.")
    parser.add_argument("--sequence-filter", nargs="*", default=None, help="Optional sequence names to keep.")
    parser.add_argument("--sample-filter", nargs="*", default=None, help="Optional sample ids to keep.")
    parser.add_argument("--limit-scenes", type=int, default=None, help="Optional limit on processed scenes.")
    parser.add_argument("--limit-sequences", type=int, default=None, help="Optional limit on processed sequences.")
    parser.add_argument("--limit-samples", type=int, default=None, help="Optional limit on processed samples.")
    parser.add_argument(
        "--seven-scenes-root",
        type=Path,
        default=default_7scenes_root(),
        help="Root directory of the 7-Scenes dataset.",
    )
    parser.add_argument(
        "--ibims-root",
        type=Path,
        default=default_ibims_root(),
        help="Root directory of the iBims dataset.",
    )
    parser.add_argument(
        "--scannet-root",
        type=Path,
        default=default_scannet_root(),
        help="Root directory of the ScanNet test dataset.",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable DEBUG logging.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger("capa").setLevel(logging.DEBUG)

    targets = ("7scenes", "ibims", "scannet") if args.dataset == "all" else (args.dataset,)
    for target in targets:
        if target == "7scenes":
            prepare_7scenes(args)
        elif target == "ibims":
            prepare_ibims(args)
        elif target == "scannet":
            prepare_scannet(args)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported dataset: {target}")


if __name__ == "__main__":
    main()

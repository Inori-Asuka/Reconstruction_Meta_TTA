# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
# Licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)
"""Run batch CAPA evaluation on prepared reproduction inputs."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from capa.eval import evaluate_repro_inputs
from capa.data.common import default_repro_input_root, REPO_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate CAPA on prepared reproduction inputs.")
    parser.add_argument("--config", "-c", type=Path, required=True, help="Path to a CAPA YAML config.")
    parser.add_argument(
        "--input-root",
        type=Path,
        default=default_repro_input_root(),
        help="Directory containing prepared .pt reproduction inputs.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "output" / "repro",
        help="Root directory for evaluation outputs.",
    )
    parser.add_argument("--datasets", nargs="+", default=["all"], help="Datasets to evaluate.")
    parser.add_argument(
        "--condition-filters",
        nargs="*",
        default=None,
        help="Optional condition-mode filters (e.g. sfm random100).",
    )
    parser.add_argument("--limit-items", type=int, default=None, help="Optional cap on evaluated items.")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device.")
    parser.add_argument("--run-name", type=str, default=None, help="Optional fixed output run name.")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest or named output directory.")
    parser.add_argument("--save-vis", action="store_true", help="Save visualizations alongside predictions.")
    parser.add_argument("--fps", type=int, default=10, help="FPS for video visualizations.")
    parser.add_argument(
        "--compute-opw",
        dest="compute_opw",
        action="store_true",
        help="Compute temporal OPW on video datasets.",
    )
    parser.add_argument(
        "--no-compute-opw",
        dest="compute_opw",
        action="store_false",
        help="Disable temporal OPW even on video datasets.",
    )
    parser.set_defaults(compute_opw=True)
    parser.add_argument("--opw-beta", type=float, default=50.0, help="Visibility weighting factor for OPW.")
    parser.add_argument("--opw-pair-batch-size", type=int, default=4, help="Frame-pair batch size for OPW.")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable DEBUG logging.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger("capa").setLevel(logging.DEBUG)

    evaluate_repro_inputs(args)


if __name__ == "__main__":
    main()

# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
# Licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)
"""Row aggregation helpers for evaluation summaries."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import math
import numpy as np


def _clean_values(values: list[float]) -> list[float]:
    return [value for value in values if not math.isnan(value)]


def _reduce_values(values: list[float], reducer: str) -> float:
    clean = _clean_values(values)
    if not clean:
        return math.nan
    array = np.asarray(clean, dtype=np.float64)
    if reducer == "sum":
        return float(np.sum(array))
    return float(np.mean(array))


def summarize_rows(
    rows: list[dict[str, Any]],
    metric_keys: tuple[str, ...],
    group_keys: tuple[str, ...],
    reducers: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    reducers = reducers or {}
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(group_key) for group_key in group_keys)
        buckets[key].append(row)

    summary_rows: list[dict[str, Any]] = []
    for key, bucket in sorted(buckets.items(), key=lambda item: item[0]):
        out = {group_key: key[index] for index, group_key in enumerate(group_keys)}
        out["count"] = len(bucket)
        for metric_key in metric_keys:
            reducer = reducers.get(metric_key, "mean")
            out[metric_key] = _reduce_values(
                [float(item.get(metric_key, math.nan)) for item in bucket],
                reducer,
            )
        summary_rows.append(out)
    return summary_rows

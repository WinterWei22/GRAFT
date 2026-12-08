"""Rule-based reward for a single-turn candidate-selection task.

The module follows the custom reward function interface exposed by ``verl``.
Supervision is supplied separately from the rendered model input.
"""

from __future__ import annotations

import json
import re
from numbers import Integral
from typing import Any, Mapping, Optional, Set


_INDEX_PATTERN = re.compile(
    r"""(?ix)
    (?<![A-Za-z0-9_])
    ["']?candidate_index["']?
    (?![A-Za-z0-9_])
    \s*[:=]\s*
    ["']?(-?\d+)["']?(?=\s*[,}\n]|\s*$)
    """
)


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        return int(value)
    return None


def _json_indices(text: str) -> Set[int]:
    values: Set[int] = set()
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, Mapping) or "candidate_index" not in obj:
            continue
        value = _as_int(obj["candidate_index"])
        if value is not None:
            values.add(value)
    return values


def extract_candidate_index(solution_str: str) -> Optional[int]:
    """Return one unambiguous, positive candidate index from a response."""

    if not isinstance(solution_str, str) or not solution_str.strip():
        return None

    values = _json_indices(solution_str)
    for match in _INDEX_PATTERN.finditer(solution_str):
        values.add(int(match.group(1)))

    if len(values) != 1:
        return None
    value = next(iter(values))
    return value if value > 0 else None


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: object,
    extra_info: object = None,
    **_: object,
) -> float:
    """Return binary correctness using caller-supplied target metadata."""

    del data_source, extra_info
    if not isinstance(ground_truth, Mapping):
        return 0.0

    target = _as_int(ground_truth.get("target_index"))
    count = _as_int(ground_truth.get("candidate_count"))
    prediction = extract_candidate_index(solution_str)

    if target is None or count is None or prediction is None:
        return 0.0
    if target <= 0 or count <= 0:
        return 0.0
    if target > count or prediction > count:
        return 0.0
    return float(prediction == target)

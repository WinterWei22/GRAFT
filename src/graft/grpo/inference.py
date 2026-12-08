"""Input and output helpers for GRPO inference."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Iterable, List, Mapping


def validate_generation(response, finish_reason, candidate_count):
    """Reject truncated responses and return only in-range selections."""
    from graft.grpo.reward import extract_candidate_index
    if finish_reason == "length":
        raise ValueError("Response truncated; increase max-tokens")
    if isinstance(candidate_count, bool) or not isinstance(candidate_count, int) or candidate_count < 1:
        raise ValueError("candidate_count must be a positive integer")
    index = extract_candidate_index(response)
    return index if index is not None and index <= candidate_count else None


def _json_default(value: object):
    """Convert scalar objects commonly produced by tabular loaders."""

    if hasattr(value, "item"):
        converted = value.item()
        if converted is not value:
            return converted
    raise TypeError(
        "Object of type {} is not JSON serializable".format(type(value).__name__)
    )


def load_records(path: Path) -> List[dict]:
    """Load JSONL or Parquet records from ``path``."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: List[dict] = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "Invalid JSON on line {} of {}".format(line_number, path)
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(
                        "Line {} of {} is not a JSON object".format(line_number, path)
                    )
                rows.append(row)
        return rows

    if suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(path).to_dict(orient="records")

    raise ValueError("Input must use a .jsonl or .parquet suffix")


def render_prompt(value: object, tokenizer: object) -> str:
    """Render a prompt string or a caller-supplied chat-message list."""

    if isinstance(value, str):
        return value
    if isinstance(value, tuple):
        value = list(value)
    elif not isinstance(value, list) and hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list):
        raise TypeError("prompt must be a string or a list of chat messages")
    if not all(
        isinstance(message, Mapping)
        and isinstance(message.get("role"), str)
        and isinstance(message.get("content"), str)
        for message in value
    ):
        raise TypeError("prompt chat messages require string role and content fields")
    return tokenizer.apply_chat_template(
        value,
        tokenize=False,
        add_generation_prompt=True,
    )


def write_jsonl_atomic(path: Path, records: Iterable[Mapping[str, object]]) -> None:
    """Write JSONL through a temporary sibling and atomically replace ``path``."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix="." + path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            for record in records:
                handle.write(
                    json.dumps(record, ensure_ascii=False, default=_json_default)
                    + "\n"
                )
        os.replace(temporary_name, path)
    except Exception:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass
        raise

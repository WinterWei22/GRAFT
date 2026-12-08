import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from graft.grpo.inference import load_records, render_prompt, write_jsonl_atomic


ROOT = Path(__file__).parents[1]


class Tokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is True
        return "|".join(message["content"] for message in messages)


def test_load_and_render_jsonl(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({"sample_id": "row", "prompt": ""}) + "\n")
    rows = load_records(source)
    assert render_prompt(rows[0]["prompt"], Tokenizer()) == ""


def test_render_chat_messages():
    prompt = [{"role": "user", "content": ""}]
    assert render_prompt(prompt, Tokenizer()) == ""


def test_render_chat_messages_loaded_from_parquet():
    prompt = np.array([{"role": "user", "content": ""}], dtype=object)
    assert render_prompt(prompt, Tokenizer()) == ""


def test_rejects_unsupported_prompt_type():
    with pytest.raises(TypeError, match="prompt"):
        render_prompt({"content": ""}, Tokenizer())


def test_selection_is_bounded_and_truncation_rejected():
    from graft.grpo.inference import validate_generation
    assert validate_generation('{"candidate_index": 2}', "stop", 2) == 2
    assert validate_generation('{"candidate_index": 3}', "stop", 2) is None
    with pytest.raises(ValueError):
        validate_generation('{"candidate_index": 1}', "length", 2)


def test_atomic_jsonl_write(tmp_path):
    output = tmp_path / "output.jsonl"
    write_jsonl_atomic(output, [{"sample_id": "row"}])
    assert json.loads(output.read_text())["sample_id"] == "row"
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_jsonl_write_normalizes_numpy_scalars(tmp_path):
    output = tmp_path / "output.jsonl"
    write_jsonl_atomic(output, [{"sample_id": np.int64(7)}])
    assert json.loads(output.read_text())["sample_id"] == 7


def test_inference_rejects_zero_top_p_before_runtime_initialization(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    run = subprocess.run(
        [
            sys.executable,
            "-m", "graft.cli.infer_grpo",
            "--model",
            str(tmp_path / "model"),
            "--input",
            str(tmp_path / "input.jsonl"),
            "--output",
            str(tmp_path / "output.jsonl"),
            "--id-field",
            "id",
            "--prompt-field",
            "prompt",
            "--batch-size",
            "1",
            "--tensor-parallel-size",
            "1",
            "--gpu-memory-utilization",
            "1",
            "--dtype",
            "auto",
            "--max-model-len",
            "1",
            "--temperature",
            "0",
            "--top-p",
            "0",
            "--max-tokens",
            "1",
            "--seed",
            "0",
            "--trust-remote-code",
            "false",
        ],
        env=env,
        text=True,
        capture_output=True,
    )
    assert run.returncode != 0
    assert "top-p must be in (0, 1]" in run.stderr

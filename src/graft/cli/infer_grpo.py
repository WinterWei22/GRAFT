"""Run batched vLLM inference over caller-supplied prompts."""

from __future__ import annotations

import argparse
from pathlib import Path

from graft.grpo.inference import load_records, render_prompt, write_jsonl_atomic, validate_generation
from graft.grpo.reward import extract_candidate_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--id-field", required=True)
    parser.add_argument("--prompt-field", required=True)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--tensor-parallel-size", required=True, type=int)
    parser.add_argument("--gpu-memory-utilization", required=True, type=float)
    parser.add_argument("--dtype", required=True)
    parser.add_argument("--max-model-len", required=True, type=int)
    parser.add_argument("--temperature", required=True, type=float)
    parser.add_argument("--top-p", required=True, type=float)
    parser.add_argument("--max-tokens", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument(
        "--trust-remote-code",
        required=True,
        choices=("true", "false"),
    )
    return parser.parse_args()


def _positive(name: str, value: int) -> None:
    if value <= 0:
        raise ValueError("{} must be positive".format(name))


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output file")
    _positive("batch-size", args.batch_size)
    _positive("tensor-parallel-size", args.tensor_parallel_size)
    _positive("max-model-len", args.max_model_len)
    _positive("max-tokens", args.max_tokens)
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("gpu-memory-utilization must be in (0, 1]")
    if not 0 < args.top_p <= 1:
        raise ValueError("top-p must be in (0, 1]")
    if args.temperature < 0:
        raise ValueError("temperature must be non-negative")

    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError(
            "vLLM is required for this command; install the optional inference dependencies"
        ) from exc

    rows = load_records(args.input)
    for row_number, row in enumerate(rows, 1):
        missing = [
            field for field in (args.id_field, args.prompt_field, "candidate_count") if field not in row
        ]
        if missing:
            raise ValueError(
                "Input row {} is missing field(s): {}".format(
                    row_number, ", ".join(missing)
                )
            )

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        trust_remote_code=args.trust_remote_code == "true",
        seed=args.seed,
    )
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    result_rows = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        prompts = [
            render_prompt(row[args.prompt_field], tokenizer) for row in batch
        ]
        outputs = llm.generate(prompts, sampling_params)
        if len(outputs) != len(batch):
            raise RuntimeError("vLLM returned a different number of outputs than inputs")
        for row, output in zip(batch, outputs):
            if not output.outputs:
                raise RuntimeError("vLLM returned an empty output")
            response = output.outputs[0].text
            result_rows.append(
                {
                    "sample_id": row[args.id_field],
                    "response": response,
                    "candidate_index": validate_generation(
                        response, output.outputs[0].finish_reason, row["candidate_count"]),
                }
            )

    write_jsonl_atomic(args.output, result_rows)


if __name__ == "__main__":
    main()

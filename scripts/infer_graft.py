#!/usr/bin/env python
"""Run GRAFT inference on structured evidence."""
import argparse
from pathlib import Path

from graft.grpo.inference import load_records, render_prompt, write_jsonl_atomic
from graft.grpo.ranking import rerank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-confidence-fallback", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output file")
    if args.top_k < 1 or args.window_size < 2 or args.passes < 1:
        raise ValueError("Invalid ranking dimensions")
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype=args.dtype, tensor_parallel_size=args.tensor_parallel_size,
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
              trust_remote_code=False, seed=args.seed)
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens, seed=args.seed)
    tokenizer = llm.get_tokenizer()
    def generate(messages):
        prompt = render_prompt(messages, tokenizer)
        if len(tokenizer.encode(prompt, add_special_tokens=False)) + args.max_tokens > args.max_model_len:
            raise ValueError("Evidence exceeds context limit; increase max-model-len, do not truncate silently")
        output = llm.generate([prompt], sampling)[0].outputs[0]
        if output.finish_reason == "length":
            raise RuntimeError("Response truncated; increase max-tokens")
        return output.text
    results = []
    for row in load_records(args.input):
        record = dict(row, candidates=row["candidates"][:args.top_k])
        result = rerank(record, generate, window_size=args.window_size, passes=args.passes,
                        confidence_fallback=not args.no_confidence_fallback)
        results.append({"sample_id": row["sample_id"], **result})
    write_jsonl_atomic(args.output, results)


if __name__ == "__main__":
    main()

"""Prepare explicit train/validation/test partitions from structured evidence JSONL."""
import argparse
from pathlib import Path

from graft.grpo.inference import load_records, write_jsonl_atomic
from graft.grpo.records import prepare_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    rows = prepare_records(load_records(args.input))
    targets = [args.output_dir / name for name in ("train.parquet", "validation.parquet", "test.jsonl")]
    if any(path.exists() for path in targets):
        raise FileExistsError("Choose an empty output directory")
    import pandas as pd
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        if rows[split]:
            pd.DataFrame(rows[split]).to_parquet(args.output_dir / (split + ".parquet"), index=False)
    write_jsonl_atomic(targets[2], rows["test"])


if __name__ == "__main__":
    main()

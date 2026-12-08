# GRAFT

## Installation

Python 3.10 or newer. Run commands from the repository root.

```bash
python -m pip install -e '.[grpo-inference]'
```

Install a compatible `verl` runtime for training. Data and weights are provided separately.

## Inputs

Set model and data paths in `configs/grpo/public_common.env`.

- **Training:** `verl` Parquet records with chat `prompt` and
  `reward_model.ground_truth` containing `target_index` and `candidate_count`.
- **Inference:** JSONL records with `sample_id`, `precursor_mz`, `adduct`,
  `observed_peaks`, and retrieval-ordered `candidates`. Each candidate contains
  `smiles` and `predicted_peaks`; peaks are `[mz, intensity]` pairs and missing
  simulation is `null`. Target labels are not needed for inference.

Keep training, validation, and test molecules separate.
Record preparation is available through `python -m graft.cli.prepare_grpo --help`.

## Training

```bash
set -a
source configs/grpo/balanced.env
set +a
bash scripts/train_graft.sh
```

Export a saved actor checkpoint before inference; substitute the checkpoint to use:

```bash
python -m verl.model_merger merge --backend fsdp \
  --local_dir outputs/grpo_train_balanced/global_step_100/actor \
  --target_dir models/grpo_trained
```

## Inference

```bash
python scripts/infer_graft.py \
  --model models/grpo_trained \
  --input data/grpo/test_evidence.jsonl \
  --output outputs/graft_predictions.jsonl
```

## License

See [dependency notices](THIRD_PARTY.md). A source-code license has not yet been
selected. GPU end-to-end validation is pending.

import json

import pytest


def example():
    return {"sample_id": "s1", "molecule_id": "mol1", "split": "train",
            "observed_peaks": [[100., 1.]], "precursor_mz": 120., "adduct": "[M+H]+",
            "target_index": 1,
            "candidates": [{"smiles": "OCC", "predicted_peaks": [[100., .5]]},
                           {"smiles": "COC", "predicted_peaks": []}]}


def test_label_is_not_used_to_render_prompt():
    from graft.grpo.records import build_prompt
    row = example()
    first = build_prompt(row)
    row["target_index"] = 2
    row["candidates"][0]["label"] = "private-label"
    row["candidates"][0]["retrieval_score"] = 99
    assert first == build_prompt(row)
    assert "private-label" not in json.dumps(first)
    assert "OCC" not in json.dumps(first)
    assert "CCO" in json.dumps(first)


def test_equivalent_structures_get_identical_prompts():
    from graft.grpo.records import build_prompt
    row = example()
    first = build_prompt(row)
    row["candidates"][0]["smiles"] = "CCO"
    assert first == build_prompt(row)


def test_molecule_overlap_across_splits_is_rejected():
    from graft.grpo.records import prepare_records
    row = example()
    other = dict(row, sample_id="s2", split="validation")
    with pytest.raises(ValueError, match="across splits"):
        prepare_records([row, other])


def test_unknown_split_and_invalid_smiles_are_rejected():
    from graft.grpo.records import prepare_records
    with pytest.raises(ValueError):
        prepare_records([dict(example(), split="unknown")])
    row = example()
    row["candidates"][0]["smiles"] = "invalid structure"
    with pytest.raises(ValueError):
        prepare_records([row])


@pytest.mark.parametrize("field,value", [("sample_id", None), ("molecule_id", None), ("molecule_id", " ")])
def test_missing_identifiers_are_rejected(field, value):
    from graft.grpo.records import prepare_records
    with pytest.raises(ValueError):
        prepare_records([dict(example(), **{field: value})])


def test_connectivity_identifiers_are_grouped():
    from graft.grpo.records import prepare_records
    first = dict(example(), molecule_id="LFQSCWFLJHTTHZ-UHFFFAOYSA-N")
    second = dict(example(), sample_id="s2", split="test", molecule_id="LFQSCWFLJHTTHZ-ABCDEFGHIJ-N")
    with pytest.raises(ValueError, match="across splits"):
        prepare_records([first, second])


def test_reward_metadata_is_separate_and_test_labels_are_not_exported():
    from graft.grpo.records import prepare_records
    rows = prepare_records([example(), dict(example(), sample_id="s2", molecule_id="mol2", split="test")])
    assert rows["train"][0]["reward_model"]["ground_truth"]["target_index"] == 1
    assert "reward_model" not in rows["test"][0]
    assert "target_index" not in json.dumps(rows["test"])


def test_loop_and_confidence_fallback():
    from graft.grpo.ranking import rerank
    candidates = example()["candidates"] * 3
    row = dict(example(), candidates=candidates)
    calls = []
    def choose(prompt):
        calls.append(prompt)
        return '{"candidate_index": 2, "confidence": "low"}'
    result = rerank(row, choose, window_size=5, passes=2)
    assert len(calls) == 4
    assert result["candidate_index"] == 1
    assert result["ranking"] == list(range(1, 7))


def test_loop_tracks_original_indices_after_promotions():
    from graft.grpo.ranking import rerank
    row = dict(example(), candidates=example()["candidates"] * 3)
    result = rerank(row, lambda _: '{"candidate_index":5,"confidence":"high"}', passes=1)
    assert result["ranking"] == [6, 1, 2, 3, 4, 5]
    assert [item["window"] for item in result["trace"]] == [[2, 3, 4, 5, 6], [1, 2, 3, 4, 6]]


def test_preparation_script_roundtrip(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path
    from graft.grpo.inference import load_records
    root = Path(__file__).parents[1]
    source = tmp_path / "evidence.jsonl"
    rows = [dict(example(), sample_id="s" + str(i), molecule_id="m" + str(i), split=split)
            for i, split in enumerate(("train", "validation", "test"))]
    source.write_text("\n".join(json.dumps(row) for row in rows))
    output = tmp_path / "prepared"
    subprocess.run([sys.executable, "-m", "graft.cli.prepare_grpo",
                    "--input", str(source), "--output-dir", str(output)],
                   env=dict(os.environ, PYTHONPATH=str(root / "src")), check=True)
    assert load_records(output / "train.parquet")[0]["candidate_count"] == 2
    test_row = load_records(output / "test.jsonl")[0]
    assert "reward_model" not in test_row
    assert test_row["candidate_count"] == 2


@pytest.mark.parametrize("response", ['{"candidate_index": 2.7}', '{"candidate_index": "2x"}',
                                     '{"candidate_index": 2e2}', '{"candidate_index": true}'])
def test_noninteger_answers_are_rejected(response):
    from graft.grpo.reward import extract_candidate_index
    assert extract_candidate_index(response) is None

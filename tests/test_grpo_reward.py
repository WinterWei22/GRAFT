from graft.grpo.reward import compute_score, extract_candidate_index
import numpy as np


def test_extracts_json_index():
    assert extract_candidate_index('{"candidate_index": 2}') == 2


def test_extracts_fenced_json_index():
    assert extract_candidate_index('```json\n{"candidate_index": 3}\n```') == 3


def test_extracts_conservative_text_fallback():
    assert extract_candidate_index('"candidate_index": 4') == 4


def test_fallback_does_not_match_a_longer_field_name():
    assert extract_candidate_index('{"not_candidate_index": 4}') is None


def test_rejects_conflicting_indices():
    text = '{"candidate_index": 2}\n{"candidate_index": 3}'
    assert extract_candidate_index(text) is None


def test_reward_checks_range_and_target():
    truth = {"target_index": 2, "candidate_count": 3}
    assert compute_score("", '{"candidate_index": 2}', truth) == 1.0
    assert compute_score("", '{"candidate_index": 4}', truth) == 0.0


def test_unreachable_target_scores_zero():
    truth = {"target_index": 0, "candidate_count": 3}
    assert compute_score("", '{"candidate_index": 1}', truth) == 0.0


def test_invalid_ground_truth_scores_zero():
    assert compute_score("", '{"candidate_index": 1}', "invalid") == 0.0


def test_reward_accepts_integral_values_from_tabular_loaders():
    truth = {"target_index": np.int64(2), "candidate_count": np.int64(3)}
    assert compute_score("", '{"candidate_index": 2}', truth) == 1.0

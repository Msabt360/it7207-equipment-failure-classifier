import pytest

from capstone.evaluate import best_threshold, classify, majority_class, metrics, threshold_table


def test_metrics_match_a_hand_count():
    result = metrics([1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 0])
    assert (result["true_positives"], result["false_negatives"]) == (2, 1)
    assert (result["false_positives"], result["true_negatives"]) == (1, 4)
    assert result["accuracy"] == 0.75
    assert result["precision"] == result["recall"] == result["f1"] == pytest.approx(0.6667)


def test_majority_baseline_has_high_accuracy_but_finds_no_failures(splits):
    actual = splits["validation"]["machine_failure"]
    assert majority_class(splits["train"]["machine_failure"]) == 0
    result = metrics(actual, [0] * len(actual))
    assert result["accuracy"] == 0.966
    assert result["recall"] == result["f1"] == 0


def test_score_equal_to_the_threshold_counts_as_failure():
    assert classify([0.39, 0.4, 0.41], 0.4).tolist() == [0, 1, 1]


def test_best_threshold_uses_f1_then_closeness_to_the_original():
    table = threshold_table([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert best_threshold(table) == 0.5
    table = threshold_table([0, 0, 1, 1], [0.1, 0.2, 0.33, 0.9])
    assert best_threshold(table) == 0.3

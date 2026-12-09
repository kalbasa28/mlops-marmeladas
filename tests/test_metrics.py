import pytest

from metrics import compute_metrics, false_positive_rate


def test_perfect_predictions_score_one():
    y_true = [0, 1, 0, 1]
    y_pred = [0, 1, 0, 1]
    assert compute_metrics(y_true, y_pred) == {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_metrics_are_for_the_toxic_class():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 0]
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)


def test_missing_every_toxic_comment_gives_zero_recall_despite_high_accuracy():
    y_true = [0] * 9 + [1]
    y_pred = [0] * 10
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["accuracy"] == pytest.approx(0.9)
    assert metrics["recall"] == 0.0


def test_probabilities_add_the_two_aucs():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    y_score = [0.1, 0.2, 0.8, 0.9]
    metrics = compute_metrics(y_true, y_pred, y_score)
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0


def test_false_positive_rate_counts_only_comments_that_are_not_toxic():
    y_true = [0, 0, 0, 0, 1]
    y_pred = [1, 0, 0, 0, 0]
    assert false_positive_rate(y_true, y_pred) == pytest.approx(0.25)

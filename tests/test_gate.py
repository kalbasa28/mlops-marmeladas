from gate import gate_failures

GATE = {"min_f1": 0.60, "min_roc_auc": 0.93, "max_fpr_identity": 0.35}


def test_good_model_passes():
    assert gate_failures({"f1": 0.64, "roc_auc": 0.94, "fpr_identity": 0.19}, GATE) == []


def test_threshold_itself_passes():
    assert gate_failures({"f1": 0.60, "roc_auc": 0.93, "fpr_identity": 0.35}, GATE) == []


def test_low_f1_fails():
    assert gate_failures({"f1": 0.55, "roc_auc": 0.94, "fpr_identity": 0.19}, GATE) == ["f1 = 0.55 (minimum 0.6)"]


def test_bias_above_the_ceiling_fails():
    metrics = {"f1": 0.57, "roc_auc": 0.94, "fpr_identity": 0.42}
    assert gate_failures(metrics, GATE) == ["f1 = 0.57 (minimum 0.6)", "fpr_identity = 0.42 (maximum 0.35)"]


def test_missing_metric_fails():
    assert len(gate_failures({"f1": 0.64, "roc_auc": 0.94}, GATE)) == 1

from gate import gate_failures

GATE = {"min_f1": 0.60, "min_roc_auc": 0.93, "max_fpr_identity": 0.35}
GOOD = {"f1": 0.64, "roc_auc": 0.94, "fpr_identity": 0.19}


def test_good_model_passes():
    assert gate_failures(GOOD, GATE) == []


def test_threshold_itself_passes():
    at_the_limits = {"f1": GATE["min_f1"], "roc_auc": GATE["min_roc_auc"], "fpr_identity": GATE["max_fpr_identity"]}
    assert gate_failures(at_the_limits, GATE) == []


def test_low_f1_fails():
    low_f1 = 0.55
    expected = [f"f1 = {low_f1} (minimum 0.6)"]
    assert gate_failures(GOOD | {"f1": low_f1}, GATE) == expected


def test_bias_above_the_ceiling_fails():
    low_f1 = 0.57
    high_fpr = 0.42
    metrics = GOOD | {"f1": low_f1, "fpr_identity": high_fpr}
    expected = [f"f1 = {low_f1} (minimum 0.6)", f"fpr_identity = {high_fpr} (maximum 0.35)"]
    assert gate_failures(metrics, GATE) == expected


def test_missing_metric_fails():
    metrics = dict(GOOD)
    del metrics["fpr_identity"]
    assert len(gate_failures(metrics, GATE)) == 1

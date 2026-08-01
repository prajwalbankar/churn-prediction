from churn_predictor.models.train import train_model


def test_train_model_runs_end_to_end():
    metrics = train_model()
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert metrics["n_train"] > 0
    assert metrics["n_test"] > 0

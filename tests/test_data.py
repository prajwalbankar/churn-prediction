from churn_predictor.data.make_sample_data import generate_sample_data


def test_generate_sample_data_shape():
    df = generate_sample_data(n_rows=500, seed=1)
    assert len(df) == 500
    assert set(df.columns) == {
        "tenure_months",
        "avg_weekly_watch_hours",
        "logins_last_30_days",
        "support_tickets_last_90_days",
        "monthly_price",
        "churned",
    }


def test_generate_sample_data_churn_is_binary():
    df = generate_sample_data(n_rows=500, seed=1)
    assert set(df["churned"].unique()).issubset({0, 1})
    # sanity check the churn rate isn't degenerate (all 0s or all 1s)
    assert 0.0 < df["churned"].mean() < 1.0

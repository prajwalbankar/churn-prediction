"""
Generates a small synthetic churn dataset so the project runs end-to-end
without requiring real subscriber data. Run with:

    uv run python -m churn_predictor.data.make_sample_data
"""

import numpy as np
import pandas as pd

from churn_predictor.config import settings


def generate_sample_data(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 60, size=n_rows)
    avg_weekly_watch_hours = rng.gamma(shape=2.0, scale=2.5, size=n_rows)
    logins_last_30_days = rng.poisson(lam=8, size=n_rows)
    support_tickets_last_90_days = rng.poisson(lam=0.3, size=n_rows)
    monthly_price = rng.choice([9.99, 14.99, 19.99], size=n_rows, p=[0.4, 0.4, 0.2])

    # Construct a churn probability that depends on the features in a realistic,
    # non-trivial way, then sample a binary label from it.
    churn_logit = (
        -1.5
        - 0.03 * tenure_months
        - 0.25 * avg_weekly_watch_hours
        - 0.08 * logins_last_30_days
        + 0.6 * support_tickets_last_90_days
        + 0.05 * monthly_price
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churned = rng.binomial(1, churn_prob)

    df = pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "avg_weekly_watch_hours": avg_weekly_watch_hours.round(2),
            "logins_last_30_days": logins_last_30_days,
            "support_tickets_last_90_days": support_tickets_last_90_days,
            "monthly_price": monthly_price,
            "churned": churned,
        }
    )
    return df


def main() -> None:
    df = generate_sample_data(seed=settings.random_seed)
    settings.sample_data_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(settings.sample_data_path, index=False)
    print(f"Wrote {len(df)} rows to {settings.sample_data_path}")
    print(f"Churn rate: {df['churned'].mean():.2%}")


if __name__ == "__main__":
    main()

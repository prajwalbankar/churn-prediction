"""
Trains a churn classifier on the sample dataset and saves the model artifact.
Run with:

    uv run python -m churn_predictor.models.train
"""

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from churn_predictor.config import settings
from churn_predictor.data.make_sample_data import generate_sample_data

FEATURE_COLUMNS = [
    "tenure_months",
    "avg_weekly_watch_hours",
    "logins_last_30_days",
    "support_tickets_last_90_days",
    "monthly_price",
]
TARGET_COLUMN = "churned"


def load_training_data() -> pd.DataFrame:
    if settings.sample_data_path.exists():
        return pd.read_csv(settings.sample_data_path)
    # Fall back to generating fresh sample data if it hasn't been created yet.
    return generate_sample_data(seed=settings.random_seed)


def train_model() -> dict:
    df = load_training_data()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=settings.random_seed, stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        random_state=settings.random_seed,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)

    y_pred_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc": roc_auc_score(y_test, y_pred_proba),
        "pr_auc": average_precision_score(y_test, y_pred_proba),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    settings.model_artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": FEATURE_COLUMNS}, settings.model_artifact_path)

    return metrics


def main() -> None:
    metrics = train_model()
    print("Training complete.")
    for key, value in metrics.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()

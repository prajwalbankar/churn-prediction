# Churn Predictor

Predicts which subscribers of a streaming service are at risk of churning in the near term, based on engagement (watch hours, logins) and account signals (tenure, support tickets, price tier).

## Stack

- **Language/env:** Python 3.11, managed with [uv](https://docs.astral.sh/uv/)
- **Model:** XGBoost classifier (scikit-learn API), trained on synthetic sample data
- **Serving:** FastAPI + Uvicorn
- **CI:** GitHub Actions (lint with ruff, test with pytest)
- **Containerization:** Docker

## Quickstart

```bash
# Install dependencies
uv sync --all-extras

# Generate synthetic sample data
uv run python -m churn_predictor.data.make_sample_data

# Train the model
uv run python -m churn_predictor.models.train

# Run the API (auto-trains a model on first call if none exists yet)
uv run uvicorn churn_predictor.api.main:app --reload
```

Then visit `http://localhost:8000/docs` for interactive API docs, or:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure_months": 3, "avg_weekly_watch_hours": 1.0, "logins_last_30_days": 2, "support_tickets_last_90_days": 2, "monthly_price": 19.99}'
```

## Running tests

```bash
uv run pytest
```

## Running with Docker

```bash
docker build -t churn-predictor .
docker run -p 8000:8000 churn-predictor
```

## Project structure

```
src/churn_predictor/
├── config.py       # central settings
├── data/           # sample data generation
├── models/         # training script
└── api/            # FastAPI service
tests/              # pytest suite covering data, model, and API layers
```

## What's real vs. what needs your input

- **Real and runnable right now:** sample data generation, model training, API serving, all tests, Docker build.
- **Needs your input before production use:** swap `make_sample_data.py` for a real data connector to your actual event/billing warehouse; confirm the churn label definition (cancel vs. non-renewal vs. downgrade) against real business rules before retraining on real data.

## Next steps

Once you start iterating on model versions/features, the natural next step is a structured experiment-tracking workflow (baseline → iterate → compare) to keep results reproducible and comparable.

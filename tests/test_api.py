from fastapi.testclient import TestClient

from churn_predictor.api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict():
    payload = {
        "tenure_months": 12,
        "avg_weekly_watch_hours": 5.0,
        "logins_last_30_days": 10,
        "support_tickets_last_90_days": 0,
        "monthly_price": 14.99,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["at_risk"], bool)

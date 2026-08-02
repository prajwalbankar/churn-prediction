from pathlib import Path

from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Central configuration for the churn predictor project."""

    sample_data_path: Path = PROJECT_ROOT / "data" / "sample" / "churn_sample.csv"
    model_artifact_path: Path = PROJECT_ROOT / "models" / "churn_model.joblib"
    random_seed: int = 42
 
    model_config = {"env_prefix": "CHURN_"}


settings = Settings()

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="DIABETES_", extra="ignore")
    artifacts_dir: Path = Path("artifacts")
    root_path: str = ""
    # Extend with DIABETES_CORS_ORIGINS=... for other ports/hosts
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://localhost:5174",
    ]
    max_body_bytes: int = Field(default=16384, ge=1024, le=1048576)
    max_concurrent_predictions: int = Field(default=2, ge=1, le=16)

    @field_validator("cors_origins")
    @classmethod
    def explicit_origins(cls, values):
        if any(v == "*" or not v.startswith(("https://", "http://")) for v in values):
            raise ValueError("Configure explicit http(s) origins; wildcard CORS is forbidden.")
        return values

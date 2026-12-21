from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache
from pathlib import Path
from pydantic import field_validator

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = PROJECT_DIR / "backend"


# Define the Settings class to hold configuration variables
class Settings(BaseSettings):
    # Add the configuration variables
    app_name: str = "Review Summarizer"
    frontend_url: str = "http://localhost:5173"
    summarizer_path: Path = PROJECT_DIR / "models" / "trained1"

    @field_validator("summarizer_path")
    @classmethod
    def resolve_summarizer_path(cls, v: Path) -> Path:
        # Relative paths are resolved from the project root; absolute ones are unchanged
        return (PROJECT_DIR / v).resolve()

    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env")

@lru_cache()
def get_settings() -> Settings:
    return Settings()


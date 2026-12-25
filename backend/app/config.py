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
    # a local model folder (Path) or a Hugging Face Hub repo id such as "user/verdikt-primera" (str)
    summarizer_path: Path | str = PROJECT_DIR / "models" / "trained1"

    @field_validator("summarizer_path", mode="before")
    @classmethod
    def resolve_summarizer_path(cls, v: str | Path) -> Path | str:
        # Absolute paths are kept as paths; relative ones are resolved from the project root.
        # A relative value with no matching local folder is taken to be a Hub repo id, which is
        # also how from_pretrained decides: a local folder always wins over a Hub name.
        path = Path(v)
        if path.is_absolute():
            return path.resolve()
        local = PROJECT_DIR / path
        if local.exists():
            return local.resolve()
        return str(v)

    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env")

@lru_cache()
def get_settings() -> Settings:
    return Settings()

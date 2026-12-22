from pathlib import Path

import pytest

from app.config import PROJECT_DIR, Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # Keep the developer's shell from leaking into these tests
    for name in ("SUMMARIZER_PATH", "APP_NAME", "FRONTEND_URL"):
        monkeypatch.delenv(name, raising=False)


def make_settings(**kwargs):
    # _env_file=None ignores backend/.env so tests don't depend on it
    return Settings(_env_file=None, **kwargs)


def test_default_summarizer_path():
    assert make_settings().summarizer_path == PROJECT_DIR / "models" / "trained1"


def test_relative_path_resolves_from_project_root(monkeypatch):
    monkeypatch.setenv("SUMMARIZER_PATH", "models/trained2/epoch_1")
    assert make_settings().summarizer_path == PROJECT_DIR / "models" / "trained2" / "epoch_1"


def test_absolute_path_is_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("SUMMARIZER_PATH", str(tmp_path))
    assert make_settings().summarizer_path == tmp_path.resolve()


def test_env_file_is_read(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("SUMMARIZER_PATH=models/trained2/epoch_2\nAPP_NAME=Test App\n")
    s = Settings(_env_file=env_file)
    assert s.summarizer_path == PROJECT_DIR / "models" / "trained2" / "epoch_2"
    assert s.app_name == "Test App"


def test_env_var_beats_env_file(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("SUMMARIZER_PATH=models/from_file\n")
    monkeypatch.setenv("SUMMARIZER_PATH", "models/from_env")
    assert Settings(_env_file=env_file).summarizer_path == PROJECT_DIR / "models" / "from_env"


def test_summarizer_path_is_a_path():
    assert isinstance(make_settings().summarizer_path, Path)

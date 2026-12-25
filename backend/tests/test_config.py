from pathlib import Path

import pytest

import app.config as config
from app.config import PROJECT_DIR, Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # Keep the developer's shell from leaking into these tests
    for name in ("SUMMARIZER_PATH", "APP_NAME", "FRONTEND_URL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def project(monkeypatch, tmp_path):
    # A fake project root with one local model folder, so tests don't depend on real models
    (tmp_path / "models" / "stage2" / "epoch_1").mkdir(parents=True)
    monkeypatch.setattr(config, "PROJECT_DIR", tmp_path)
    return tmp_path


def make_settings(**kwargs):
    # _env_file=None ignores backend/.env so tests don't depend on it
    return Settings(_env_file=None, **kwargs)


def test_default_summarizer_path():
    assert make_settings().summarizer_path == PROJECT_DIR / "models" / "trained1"


def test_relative_path_resolves_from_project_root(monkeypatch, project):
    monkeypatch.setenv("SUMMARIZER_PATH", "models/stage2/epoch_1")
    assert make_settings().summarizer_path == (project / "models" / "stage2" / "epoch_1").resolve()


def test_absolute_path_is_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("SUMMARIZER_PATH", str(tmp_path))
    assert make_settings().summarizer_path == tmp_path.resolve()


def test_local_folder_is_a_path(monkeypatch, project):
    monkeypatch.setenv("SUMMARIZER_PATH", "models/stage2/epoch_1")
    assert isinstance(make_settings().summarizer_path, Path)


def test_hub_repo_id_is_kept_as_a_string(monkeypatch, project):
    monkeypatch.setenv("SUMMARIZER_PATH", "someuser/verdikt-primera")
    value = make_settings().summarizer_path
    assert value == "someuser/verdikt-primera"
    assert isinstance(value, str)


def test_local_folder_wins_over_hub_name(monkeypatch, project):
    # "models/stage2" could also be a Hub repo id, but the local folder exists, so it's used
    monkeypatch.setenv("SUMMARIZER_PATH", "models/stage2")
    assert make_settings().summarizer_path == (project / "models" / "stage2").resolve()


def test_env_file_is_read(project):
    env_file = project / ".env"
    env_file.write_text("SUMMARIZER_PATH=models/stage2/epoch_1\nAPP_NAME=Test App\n")
    s = Settings(_env_file=env_file)
    assert s.summarizer_path == (project / "models" / "stage2" / "epoch_1").resolve()
    assert s.app_name == "Test App"


def test_env_var_beats_env_file(monkeypatch, project):
    env_file = project / ".env"
    env_file.write_text("SUMMARIZER_PATH=someuser/from-file\n")
    monkeypatch.setenv("SUMMARIZER_PATH", "someuser/from-env")
    assert Settings(_env_file=env_file).summarizer_path == "someuser/from-env"

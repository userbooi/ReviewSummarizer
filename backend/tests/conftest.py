from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from transformers import AutoTokenizer

import app.main as main
from app.config import get_settings
from app.services.summarizer import Summarizer


class FakeSummarizer:
    """Stands in for the real model so API tests run in milliseconds."""

    def __init__(self, summarizer_path):
        self.summarizer_path = summarizer_path
        self.calls = []

    def summarize(self, texts):
        self.calls.append(texts)
        return "fake summary"


@pytest.fixture
def client(monkeypatch):
    # Swap the class before the lifespan creates it, so the real model never loads
    monkeypatch.setattr(main, "Summarizer", FakeSummarizer)
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def fake_summarizer(client):
    return main.app.state.summarizer


@pytest.fixture(scope="session")
def model_path():
    path = get_settings().summarizer_path
    # a Hub repo id (str) downloads on first use, so only local folders are checked
    if isinstance(path, Path) and not (path / "tokenizer.json").exists():
        pytest.skip(f"no trained model at {path}")
    return path


@pytest.fixture(scope="session")
def tokenizer_only_summarizer(model_path):
    """A Summarizer with the real tokenizer but no model, for testing preprocessing."""
    s = Summarizer.__new__(Summarizer)
    s.tokenizer = AutoTokenizer.from_pretrained(model_path)
    s.doc_sep_id = s.tokenizer.convert_tokens_to_ids("<doc-sep>")
    return s

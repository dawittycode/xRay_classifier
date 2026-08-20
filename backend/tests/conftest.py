from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TEST_BACKBONE", "tiny")
os.environ.setdefault("RESEARCH_UPLOADS", "true")
os.environ.setdefault("ALLOW_RESEARCH_LOCK", "true")

import pytest
from spine_ai.db.session import Base, engine


@pytest.fixture(autouse=True)
def clean_database() -> None:
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr("spine_ai.settings.settings.data_root", tmp_path / "original")
    monkeypatch.setattr("spine_ai.settings.settings.derived_root", tmp_path / "derived")
    monkeypatch.setattr("spine_ai.settings.settings.model_root", tmp_path / "models")
    monkeypatch.setattr("spine_ai.settings.settings.client_secret_file", tmp_path / "client_secret")
    monkeypatch.setattr("spine_ai.settings.settings.session_secret_file", tmp_path / "session_secret")
    return tmp_path

"""Shared fixtures. Tests never read the developer's .env file or environment."""

import os

import pytest

from skypulse.config import Settings
from skypulse.providers.mock import MockDesktop


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.upper().startswith("SKYPULSE_") or name.upper() in {
            "GEMINI_API_KEY",
            "GROQ_API_KEY",
        }:
            monkeypatch.delenv(name)
    monkeypatch.setitem(Settings.model_config, "env_file", None)


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def desktop() -> MockDesktop:
    return MockDesktop()

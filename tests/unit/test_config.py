from pathlib import Path

import pytest
from pydantic import ValidationError

from skypulse.config import Settings

ROOT = Path(__file__).parents[2]


def test_defaults_are_safe(settings: Settings) -> None:
    assert settings.host == "127.0.0.1"
    assert {
        settings.screen_provider,
        settings.speech_provider,
        settings.model_provider,
        settings.desktop_provider,
    } == {"mock"}
    assert settings.gemini_api_key is None


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKYPULSE_MODE", "sequential")
    monkeypatch.setenv("SKYPULSE_PORT", "9001")
    settings = Settings()
    assert (settings.mode, settings.port) == ("sequential", 9001)


def test_environment_overrides_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("SKYPULSE_PORT=9001\nSKYPULSE_MODE=sequential\n")
    monkeypatch.setitem(Settings.model_config, "env_file", str(env_file))
    monkeypatch.setenv("SKYPULSE_PORT", "9002")
    settings = Settings()
    assert (settings.mode, settings.port) == ("sequential", 9002)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.com", "::"])
def test_network_hosts_are_rejected(host: str) -> None:
    with pytest.raises(ValidationError, match="loopback"):
        Settings(host=host)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_hosts_are_accepted(host: str) -> None:
    assert Settings(host=host).host == host


def test_keys_are_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    settings = Settings()
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "not-a-real-key"
    assert "not-a-real-key" not in repr(settings) + settings.model_dump_json()


def test_env_example_matches_defaults_and_has_no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(Settings.model_config, "env_file", str(ROOT / ".env.example"))
    from_example = Settings()
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    assert from_example == Settings()

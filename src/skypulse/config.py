"""Central configuration. Every setting is defined, defaulted and validated here.

Priority: constructor arguments, then environment variables, then .env, then defaults.
"""

import ipaddress
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from skypulse.models import Rect


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SKYPULSE_",
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
        populate_by_name=True,
    )

    mode: Literal["sequential", "concurrent"] = "sequential"
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "text"] = "json"

    # Names are resolved by providers/registry.py, so adding one needs no change here.
    screen_provider: str = "mock"
    speech_provider: str = "mock"
    model_provider: str = "mock"
    desktop_provider: str = "mock"

    # Agent limits. Live execution is deliberately not a setting: it must be requested per run.
    approved_apps: tuple[str, ...] = ("mock.browser", "skypulse.testapp")
    max_steps: int = Field(default=5, ge=1, le=20)
    capture_timeout_s: float = Field(default=5, gt=0)
    model_timeout_s: float = Field(default=30, gt=0)
    action_timeout_s: float = Field(default=10, gt=0)
    settle_s: float = Field(default=0.2, ge=0, le=5)

    # Concurrent mode only
    speculate: bool = True  # Ask the model while speech is being finalized. Costs extra calls.
    model_retries: int = Field(default=2, ge=0, le=5)  # Per step
    retry_delay_s: float = Field(default=0.25, ge=0, le=10)  # Doubles each time
    max_inflight: int = Field(default=2, ge=1, le=4)  # Including requests being cancelled
    action_queue_size: int = Field(default=4, ge=1, le=16)
    action_ttl_s: float = Field(default=3, gt=0, le=30)
    change_wait_s: float = Field(default=5, gt=0, le=60)  # When the model says to wait

    gemini_model: str = Field(default="gemini-3.5-flash-lite", pattern=r"^[a-z0-9.-]+$")
    groq_model: str = Field(default="qwen/qwen3.8-27b", pattern=r"^[a-z0-9./-]+$")
    browser_headless: bool = False
    dashboard_target: Literal["browser", "mock"] = "browser"

    # Screen observation
    observe_fps: float = Field(default=15, gt=0, le=30)
    observe_monitor: int = Field(default=1, ge=1)
    observe_region: Rect | None = None  # Screen points. The whole monitor if unset.
    observe_max_edge: int | None = Field(default=None, ge=64)  # Shrink larger images.

    # Voice
    audio_provider: str = "mock"
    voice_stable_ms: int = Field(default=50, ge=0, le=2000)
    voice_intent_ttl_s: float = Field(default=10, gt=0, le=60)

    # SecretStr keeps keys out of logs, reprs and tracebacks.
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    groq_api_key: SecretStr | None = Field(default=None, validation_alias="GROQ_API_KEY")

    @field_validator("host")
    @classmethod
    def _loopback_only(cls, value: str) -> str:
        """This app will control the desktop, so it must not be reachable from the network."""
        if value == "localhost":
            return value
        try:
            if ipaddress.ip_address(value).is_loopback:
                return value
        except ValueError:
            pass
        raise ValueError("host must be a loopback address such as 127.0.0.1")

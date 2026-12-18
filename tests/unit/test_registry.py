import pytest

from skypulse.config import Settings
from skypulse.models import ProviderHealth
from skypulse.providers import registry
from skypulse.providers.mock import MockModel
from skypulse.providers.registry import UnknownProviderError, create_providers


@pytest.mark.parametrize("role", ["screen", "speech", "model", "desktop"])
def test_unknown_provider_lists_the_options(role: str) -> None:
    settings = Settings.model_validate({f"{role}_provider": "nope"})
    with pytest.raises(UnknownProviderError, match=f"Unknown {role} provider 'nope'.*mock"):
        create_providers(settings)


def test_a_provider_can_be_swapped_by_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    class OtherModel(MockModel):
        name = "other"

    monkeypatch.setitem(registry.MODELS, "other", lambda _: OtherModel())
    providers = create_providers(Settings(model_provider="other"))
    assert providers.model.name == "other"
    assert providers.screen.name == "mock"


async def test_failed_start_closes_everything(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    providers = create_providers(settings)

    async def fail() -> None:
        raise RuntimeError("no model")

    monkeypatch.setattr(providers.model, "start", fail)
    with pytest.raises(RuntimeError, match="no model"):
        await providers.start()
    assert not any(h.healthy for h in (await providers.health()).values())


async def test_one_failed_close_does_not_block_the_others(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    providers = create_providers(settings)
    await providers.start()

    async def fail() -> None:
        raise RuntimeError("stuck")

    monkeypatch.setattr(providers.desktop, "close", fail)
    await providers.close()
    report = await providers.health()
    assert [role for role, h in report.items() if h.healthy] == ["desktop"]


async def test_health_errors_are_reported_without_details(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    providers = create_providers(settings)
    await providers.start()

    async def fail() -> ProviderHealth:
        raise RuntimeError("secret detail")

    monkeypatch.setattr(providers.speech, "health", fail)
    report = await providers.health()
    assert not report["speech"].healthy
    assert "secret" not in report["speech"].detail

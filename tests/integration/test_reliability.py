"""Replay the same model decisions through both session modes."""

import pytest

from skypulse.agents.sequential import RunStatus
from skypulse.config import Settings
from skypulse.models import TypeText
from skypulse.providers.mock import MockDesktop, MockModel
from skypulse.providers.registry import create_providers
from skypulse.session import agent_session


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
async def test_replayed_type_command_is_not_applied_twice(mode: str) -> None:
    settings = Settings(settle_s=0).model_copy(update={"mode": mode})
    desktop = MockDesktop()
    providers = create_providers(settings, desktop)
    assert isinstance(providers.model, MockModel)
    command = "enter asha as the name"
    action = TypeText(target_label="Name", text="Asha", box=desktop.box_for("Name"))
    providers.model.responses[command] = [action, action]
    async with agent_session(settings, providers=providers, live=True) as session:
        result = await session.run(command)
        assert desktop.widget("Name").text == "Asha"
        assert result.status is RunStatus.FAILED

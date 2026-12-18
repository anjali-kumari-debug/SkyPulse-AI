"""Safety rules that do not depend on the mode, model or desktop."""

import re
from collections.abc import Collection

from skypulse.errors import PolicyError
from skypulse.models import Action, Click, PressKey, TypeText

# A word list can miss unusual labels. The approved-app list is the stronger protection.
SENSITIVE = re.compile(
    r"\b(delete|remove|erase|send|submit|pay|buy|purchase|order|checkout|transfer"
    r"|sign\s?out|log\s?out|password)\b",
    re.IGNORECASE,
)


def require_approved(app_id: str, approved: Collection[str]) -> None:
    if app_id not in approved:
        raise PolicyError(f"App {app_id!r} is not approved")


def needs_confirmation(action: Action, instruction: str) -> bool:
    match action:
        case Click() | TypeText():
            return bool(SENSITIVE.search(f"{instruction} {action.target_label}"))
        case PressKey():
            return bool(SENSITIVE.search(instruction))
        case _:
            return False

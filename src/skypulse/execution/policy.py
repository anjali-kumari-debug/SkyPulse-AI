"""Safety rules that do not depend on the mode, model or desktop."""

import re
from collections.abc import Collection, Sequence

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


def require_new_click(action: Action, history: Sequence[Action]) -> None:
    """The local app has single-click controls. Never replay the last click.

    Models can slightly shift a box or rename the same control on the next step.
    A fresh instruction starts with empty history.
    """
    if not history or not isinstance(action, Click):
        return
    previous = history[-1]
    if not isinstance(previous, Click):
        return
    box, old = action.box, previous.box
    same_position = (
        2 * old.x_min <= box.x_min + box.x_max <= 2 * old.x_max
        and 2 * old.y_min <= box.y_min + box.y_max <= 2 * old.y_max
    )
    label = action.target_label.strip().casefold()
    if same_position or (label and label == previous.target_label.strip().casefold()):
        raise PolicyError("Blocked a consecutive click on the same control")


def needs_confirmation(action: Action, instruction: str) -> bool:
    match action:
        case Click() | TypeText():
            return bool(SENSITIVE.search(f"{instruction} {action.target_label}"))
        case PressKey():
            return bool(SENSITIVE.search(instruction))
        case _:
            return False

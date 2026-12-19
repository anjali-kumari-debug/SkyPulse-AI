"""Safety rules that do not depend on the mode, model or desktop."""

import re
from collections.abc import Collection, Sequence

from skypulse.errors import PolicyError
from skypulse.models import Action, Click, Key, NoAction, PressKey, Scroll, Stop, TypeText
from skypulse.perception.interpret import normalize

# A word list can miss unusual labels. The approved-app list is the stronger protection.
SENSITIVE = re.compile(
    r"\b(delete|remove|erase|send|submit|pay|buy|purchase|order|checkout|transfer"
    r"|sign\s?out|log\s?out|password)\b",
    re.IGNORECASE,
)


def require_approved(app_id: str, approved: Collection[str]) -> None:
    if app_id not in approved:
        raise PolicyError(f"App {app_id!r} is not approved")


def require_new_input(action: Action, history: Sequence[Action]) -> None:
    """Prevent consecutive replays of the same click or text insertion.

    Models can slightly shift a box or rename the same control on the next step.
    A fresh instruction starts with empty history.
    """
    if not history or not isinstance(action, (Click, TypeText)):
        return
    previous = history[-1]
    if isinstance(action, TypeText):
        if not isinstance(previous, TypeText) or action.text != previous.text:
            return
    elif not isinstance(previous, Click):
        return
    box, old = action.box, previous.box
    same_position = (
        2 * old.x_min <= box.x_min + box.x_max <= 2 * old.x_max
        and 2 * old.y_min <= box.y_min + box.y_max <= 2 * old.y_max
    )
    label = action.target_label.strip().casefold()
    if same_position or (label and label == previous.target_label.strip().casefold()):
        if isinstance(action, TypeText):
            raise PolicyError("Blocked consecutive identical text in the same field")
        raise PolicyError("Blocked a consecutive click on the same control")


def needs_confirmation(action: Action, instruction: str) -> bool:
    match action:
        case Click() | TypeText():
            return bool(SENSITIVE.search(f"{instruction} {action.target_label}"))
        case PressKey():
            return bool(SENSITIVE.search(instruction))
        case _:
            return False


_ONE_ACTION = {"scroll up", "scroll down"} | {f"press {key.value}" for key in Key}


def completes(action: Action, instruction: str) -> bool:
    """True if this action is, word for word, the whole instruction.

    Models tend to repeat scrolls and key presses, because the screen rarely shows that they
    happened. These commands name exactly one action, so there is nothing left to ask.
    """
    if isinstance(action, Scroll):
        name = f"scroll {action.direction}"
    elif isinstance(action, PressKey):
        name = f"press {action.key.value}"
    else:
        return False
    return name in _ONE_ACTION and normalize(instruction) == name


def _button_name(label: str) -> str:
    return " ".join(label.casefold().split()).removesuffix(" button")


def require_requested_action(action: Action, instruction: str) -> None:
    """Bind unambiguous direct commands to user input independently of the model.

    Limit the check to explicit single-control commands. A multi-step goal can
    legitimately require actions that do not repeat words from the instruction.
    """
    if isinstance(action, (Stop, NoAction)):
        return
    words = normalize(instruction)
    target = re.fullmatch(
        r"(?:click|tap|hit)(?: on)? (search|cancel|save|delete|name|query|filter)(?: button)?",
        words,
    )
    if target and (not isinstance(action, Click) or _button_name(action.target_label) != target[1]):
        raise PolicyError("The action conflicts with the requested control")
    if words in ("scroll up", "scroll down") and (
        not isinstance(action, Scroll) or action.direction != words.split()[-1]
    ):
        raise PolicyError("The action conflicts with the requested scroll")
    if words in {f"press {key.value}" for key in Key} and (
        not isinstance(action, PressKey) or action.key.value != words.split()[-1]
    ):
        raise PolicyError("The action conflicts with the requested key")


def require_button_match(action: Action, button: str) -> None:
    """Verify the trusted hit test, including sensitive controls and typing misfires."""
    if not isinstance(action, Click) or _button_name(action.target_label) != button.casefold():
        raise PolicyError("The pointer is over a different button than the one proposed")


# IDs, labels and placeholders shared by the isolated page and mock desktop.
_FIELD_LABELS = {
    "name": {"name", "enter a name"},
    "query": {"query", "search", "search directory", "search by name"},
    "filter": {"filter", "people", "filter list"},
}


def require_field_match(action: TypeText, field: str | None) -> None:
    label = " ".join(action.target_label.casefold().split()).removesuffix(" field")
    if not field or label not in _FIELD_LABELS.get(field.casefold(), set()):
        raise PolicyError("The pointer is not over the proposed text field")

"""Decides what a transcript means for the current intent. Rules only; no model calls.

It does not work out *how* to do something, only whether this is an instruction, a request
to cancel, or neither. When a retraction is unclear it cancels: repeating an instruction is
cheaper than undoing a wrong click.
"""

import re
from dataclasses import dataclass
from enum import Enum, auto

_TYPING = "type|enter|write|fill|input"
_CLEAR = "click|press|tap|scroll"  # Instructions wherever they appear.
# These are also everyday words ("I need to go"), so they count only at the start of a clause.
_VERBS = f"{_CLEAR}|{_TYPING}|hit|select|choose|open|close|go|search|save|delete"
_COMPLETE_ALONE = {"scroll", "save", "delete", "search", "close"}
_LEAD = (
    r"(?:(?:please|now|then|and|so|okay|ok|yes|yeah|um|uh|just|can you|could you|would you"
    r"|i want to|i want you to|go ahead and)\b\W*)*"
)
_MARKER = r"(?:actually|wait|sorry|no|i mean|scratch that|correction|never ?mind|instead)"
_FLAGS = re.IGNORECASE

_VERB = re.compile(rf"(?:(?:^|[,.;:!?…]|\s-)\W*{_LEAD}(?:{_VERBS})|\b(?:{_CLEAR}))\b", _FLAGS)
_STARTS_TYPING = re.compile(rf"^\W*{_LEAD}(?:{_TYPING})\b", _FLAGS)
_LEADING = re.compile(rf"^\W*{_LEAD}", _FLAGS)

# "click save, actually, click cancel": what comes before the new clause is dropped.
_CORRECTION = re.compile(rf"\b(?:{_MARKER}\b\W*)+(?={_LEAD}(?:{_VERBS})\b)", _FLAGS)
# "stop", "don't click that", "cancel the click"
_REFUSAL = re.compile(
    rf"^\W*(?:(?:{_MARKER}|oh|okay|ok|please)\b\W*)*(?:stop|cancel|abort|forget it|hold on"
    r"|don't|do not)\b",
    _FLAGS,
)
_LATER_CLAUSE = re.compile(
    rf"(?:[,.;!]|\b(?:instead|just|but)\b)\W*(?={_LEAD}(?:{_VERBS})\b)", _FLAGS
)
_STARTS_MARKER = re.compile(rf"^\W*(?:oh\W+)?{_MARKER}\b", _FLAGS)
# A retraction after an instruction, with no clear replacement: "click save, no"
_RETRACTED = re.compile(
    rf"\b(?:{_MARKER}|don't|do not|stop|hold on|forget it)\W*$"
    r"|\b(?:actually|i mean|scratch that|never ?mind|forget it)\b"
    r"|[,.;…]\W*(?:no|wait|sorry|stop)\b"
    rf"|\b(?:don't|do not)\s+(?:do|{_VERBS})\b",
    _FLAGS,
)
_FILLER = {"um", "uh", "er", "erm", "please", "the"}
_NOT_A_TARGET = {"a", "an", "on", "in", "to", "at", "and", "into", "for"}


class Meaning(Enum):
    ACTION = auto()
    CANCEL = auto()
    INCOMPLETE = auto()  # An instruction without its target: "click the"
    OTHER = auto()  # Chatter or noise


@dataclass(frozen=True)
class Interpretation:
    meaning: Meaning
    instruction: str = ""
    key: str = ""  # Equal keys mean the same instruction.


def normalize(text: str) -> str:
    words = re.sub(r"[^\w\s']", " ", text.casefold()).split()
    return " ".join(w for w in words if w not in _FILLER)


def _drop_corrected(text: str) -> str:
    start = 0
    for match in _CORRECTION.finditer(text):
        before = normalize(text[start : match.start()]).split()
        # In "click no", the word is a button label rather than a correction.
        if not before or not re.fullmatch(_VERBS, before[-1]) or len(before) > 1:
            start = match.end()
    return text[start:]


def interpret(text: str) -> Interpretation:
    text = " ".join(text.replace("\u2019", "'").split())
    if not normalize(text):
        return Interpretation(Meaning.OTHER)

    # Dictated text may contain any words, so corrections inside it are left to the model.
    typing = _STARTS_TYPING.search(text) is not None
    if not typing:
        text = _drop_corrected(text)
        typing = _STARTS_TYPING.search(text) is not None
    if not typing and _REFUSAL.search(text):
        later = _LATER_CLAUSE.search(text)
        if not later:
            return Interpretation(Meaning.CANCEL)
        text = text[later.end() :]
        typing = _STARTS_TYPING.search(text) is not None

    verb = _VERB.search(text)
    if not verb:
        cancels = _STARTS_MARKER.search(text) is not None
        return Interpretation(Meaning.CANCEL if cancels else Meaning.OTHER)

    target = text[verb.end() :]
    has_target = any(w not in _NOT_A_TARGET for w in normalize(target).split())
    if not has_target and verb.group().split()[-1].casefold() not in _COMPLETE_ALONE:
        return Interpretation(Meaning.INCOMPLETE)
    if not typing:
        retracted = _RETRACTED.search(target)
        # Again allow a label: in "click no", nothing comes between the verb and the word.
        if retracted and normalize(target[: retracted.start()]):
            return Interpretation(Meaning.CANCEL)

    bare = _LEADING.sub("", text)
    # Capitals and punctuation matter only when they will be typed.
    return Interpretation(Meaning.ACTION, text, bare if typing else normalize(bare))

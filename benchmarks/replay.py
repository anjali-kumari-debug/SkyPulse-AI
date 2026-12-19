"""Stands in for Groq's servers, so changes can be compared for free and under equal conditions.

Everything up to the network is real: image preparation, request building and stream reading.
Answers are scripted, and arrive after delays recorded from the real model. It says nothing
about the model's accuracy, and leaves out upload and connection time.
"""

import asyncio
import json
import random
import re
from collections.abc import AsyncIterator, Callable, Sequence
from time import perf_counter_ns

import httpx2
from pydantic import SecretStr

from skypulse.config import Settings
from skypulse.providers.browser.session import REGION
from skypulse.providers.groq import Y_SCALE, GroqModel
from skypulse.providers.mock import MockDesktop

# The 5 cases use different quantiles in the same round, so no case gets only slow answers.
SPREAD = 5

# Below the first screenful of the test page, after one scroll of 300 pixels.
ARCHIVE = (800, 490, 950, 540)


class ReplayModel(GroqModel):
    """``delays_ms`` are recorded request times. ``moved`` tells whether Search has moved."""

    def __init__(
        self,
        delays_ms: Sequence[float],
        moved: Callable[[], bool] = lambda: False,
        seed: str = "",
    ) -> None:
        self.arrivals: list[int] = []
        self._delays_ms = delays_ms
        self._seed = seed
        self._trial = ""
        self._moved = moved
        self._id = Settings().groq_model
        super().__init__(SecretStr("replay"), self._id, httpx2.MockTransport(self._handle))

    def begin_trial(self, scenario: str) -> None:
        self._trial = scenario

    def delay_ms(self, completed_actions: int) -> float:
        """Extra drafts and retries must never shift a later logical action's delay."""
        key = f"{self._seed}:{self._trial}:{completed_actions}"
        return random.Random(key).choice(self._delays_ms)

    async def _handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            return httpx2.Response(200, json={"data": [{"id": self._id}]})
        self.arrivals.append(perf_counter_ns())
        content = json.loads(request.content)["messages"][-1]["content"]
        prompt = "".join(part.get("text", "") for part in content)
        return httpx2.Response(200, content=self._answer(prompt, self._moved()))

    async def _answer(self, prompt: str, moved: bool) -> AsyncIterator[bytes]:
        await asyncio.sleep(self.delay_ms(_completed(prompt)) / 1000)
        body = json.dumps({"final_intent": "", "actions": [scripted(prompt, moved)]})
        # Groq sends the whole answer at nearly the same moment, as measured.
        for text, reason in ((body[:20], None), (body[20:], None), ("", "stop")):
            event = {"choices": [{"delta": {"content": text}, "finish_reason": reason}]}
            yield f"data: {json.dumps(event)}\n\n".encode()


def _completed(prompt: str) -> int:
    return len(re.findall(r"^\d+\. ", prompt.partition("Already done:")[2], re.MULTILINE))


def scripted(prompt: str, moved: bool) -> dict[str, object]:
    """The next action of a perfect model for the instruction in this prompt."""
    found = re.search(r"^Instruction: (.*)$", prompt, re.MULTILINE)
    steps = re.finditer(
        r"type (?P<text>\w+)(?:.*?\b(?P<field>name|search)\b)?|(?P<scroll>scroll)"
        r"|click (?:the |on )*(?P<button>cancel|save|search|archive)",
        # The recognizer sometimes puts names in quotation marks.
        re.sub(r"[^\w\s]", "", found.group(1).casefold()) if found else "",
    )
    done = _completed(prompt)
    remaining = list(steps)[done:]
    if not remaining:
        return {"kind": "stop"}
    step = remaining[0]
    if step["scroll"]:
        return {"kind": "scroll", "direction": "down"}
    if step["button"] == "archive":
        x1, y1, x2, y2 = ARCHIVE
        box = [x1, y1 / Y_SCALE, x2, y2 / Y_SCALE]
        return {"kind": "click", "target_label": "Archive", "bbox_2d": box}
    layout = MockDesktop()
    if moved:
        layout.move_widget("Search", 330, 200)

    def target(widget: str, label: str) -> dict[str, object]:
        box = layout.box_for(widget)
        x, y = REGION.width / 1000, REGION.height / 1000 / Y_SCALE
        return {
            "target_label": label,
            "bbox_2d": [box.x_min * x, box.y_min * y, box.x_max * x, box.y_max * y],
        }

    if step["text"]:
        field = ("Query", "Search") if step["field"] == "search" else ("Name", "Name")
        return {"kind": "type_text", "text": step["text"], **target(*field)}
    name = step["button"].capitalize()
    return {"kind": "click", **target(name, name)}


def delay_for(recorded_ms: list[float], case_index: int, number: int, rounds: int) -> float:
    """The same trial always gets the same delay, spread evenly over the recorded ones."""
    ordered = sorted(recorded_ms)
    place = ((number - 1) * SPREAD + case_index * 2 % SPREAD + 0.5) / (rounds * SPREAD)
    return ordered[int(place % 1 * len(ordered))]

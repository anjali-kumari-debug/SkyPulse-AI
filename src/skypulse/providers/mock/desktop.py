"""An in-memory desktop. MockScreen sees it and MockDesktopExecutor acts on it."""

from dataclasses import dataclass, field
from typing import Literal

from skypulse.models import Box, Key, Point, Rect

type Color = tuple[int, int, int]

BACKGROUND: Color = (250, 250, 250)
COLORS: dict[str, Color] = {"button": (170, 200, 225), "text_field": (255, 255, 255)}
FOCUSED: Color = (255, 240, 180)


@dataclass
class Widget:
    label: str
    kind: Literal["button", "text_field"]
    rect: Rect
    text: str = ""


@dataclass(frozen=True)
class DesktopEvent:
    """What actually happened, so tests need not trust the agent's own account."""

    kind: Literal["click", "type", "key", "scroll"]
    target: str | None
    detail: str = ""


def _default_widgets() -> list[Widget]:
    return [
        Widget("Search", "button", Rect(x=330, y=20, width=60, height=20)),
        Widget("Query", "text_field", Rect(x=146, y=20, width=176, height=20)),
        Widget("Filter", "text_field", Rect(x=306, y=80, width=76, height=16)),
        Widget("Name", "text_field", Rect(x=60, y=90, width=200, height=20)),
        Widget("Save", "button", Rect(x=60, y=200, width=60, height=20)),
        Widget("Cancel", "button", Rect(x=140, y=200, width=60, height=20)),
        Widget("Delete", "button", Rect(x=220, y=200, width=60, height=20)),
    ]


@dataclass
class MockDesktop:
    # A non-zero origin exposes code that forgets to add the window position.
    region: Rect = field(default_factory=lambda: Rect(x=100, y=50, width=400, height=260))
    widgets: list[Widget] = field(default_factory=_default_widgets)
    window_id: int = 1
    app_id: str = "mock.browser"
    focused: str | None = None
    scroll_offset: int = 0
    events: list[DesktopEvent] = field(default_factory=list)

    # Widget positions are relative to the window; input points are absolute.

    def widget(self, label: str) -> Widget:
        for widget in self.widgets:
            if widget.label == label:
                return widget
        raise KeyError(f"no widget labelled {label!r}")

    def box_for(self, label: str) -> Box:
        """The normalized box a perfect model would return for this widget."""
        r, window = self.widget(label).rect, self.region
        return Box(
            x_min=r.x * 1000 // window.width,
            y_min=r.y * 1000 // window.height,
            x_max=(r.x + r.width) * 1000 // window.width,
            y_max=(r.y + r.height) * 1000 // window.height,
        )

    def move_widget(self, label: str, x: int, y: int) -> None:
        """Simulate a layout change, for example while the model is thinking."""
        widget = self.widget(label)
        widget.rect = widget.rect.model_copy(update={"x": x, "y": y})

    def hit_test(self, point: Point) -> Widget | None:
        if not self.region.contains(point):
            raise ValueError(f"point {point} is outside the window")
        local = (point[0] - self.region.x, point[1] - self.region.y)
        # Later widgets are drawn on top, so they receive the click.
        return next((w for w in reversed(self.widgets) if w.rect.contains(local)), None)

    def click(self, point: Point) -> None:
        hit = self.hit_test(point)
        self.focused = hit.label if hit and hit.kind == "text_field" else None
        self.events.append(DesktopEvent("click", hit.label if hit else None))

    def type_text(self, text: str) -> None:
        if self.focused:
            self.widget(self.focused).text += text
        self.events.append(DesktopEvent("type", self.focused, text))

    def press_key(self, key: Key) -> None:
        if key is Key.BACKSPACE and self.focused:
            widget = self.widget(self.focused)
            widget.text = widget.text[:-1]
        self.events.append(DesktopEvent("key", self.focused, key.value))

    def scroll(self, direction: Literal["up", "down"], amount: int) -> None:
        self.scroll_offset = max(
            0, self.scroll_offset + (amount if direction == "down" else -amount)
        )
        self.events.append(DesktopEvent("scroll", None, f"{direction} {amount}"))

    def render(self) -> bytes:
        """Draw widgets as flat RGB rectangles. Enough to detect movement and focus, not text."""
        width, height = self.region.width, self.region.height
        image = bytearray(bytes(BACKGROUND) * (width * height))
        for widget in self.widgets:
            color = FOCUSED if widget.label == self.focused else COLORS[widget.kind]
            r = widget.rect
            left, right = max(0, r.x), min(width, r.x + r.width)
            if left >= right:
                continue
            row = bytes(color) * (right - left)
            for y in range(max(0, r.y), min(height, r.y + r.height)):
                start = (y * width + left) * 3
                image[start : start + len(row)] = row
        return bytes(image)

"""Synthetic screen for tests and benchmarks. No display or permission needed."""

import threading
from typing import override

import numpy as np

from skypulse.models import Rect
from skypulse.perception.source import FrameSource, RawImage


class SyntheticSource(FrameSource):
    """A window with a moving bar. ``scale`` imitates a Retina capture."""

    def __init__(self, region: Rect | None = None, *, scale: int = 1, moving: bool = True) -> None:
        self.region = region or Rect(x=0, y=0, width=400, height=300)
        self.scale = scale
        self.moving = moving
        self.grabs = 0
        self.closed = False
        self.threads: set[int] = set()
        height, width = self.region.height * scale, self.region.width * scale
        self._canvas = np.full((height, width, 4), 230, dtype=np.uint8)

    @override
    def open(self) -> None:
        self.threads.add(threading.get_ident())

    @override
    def grab(self) -> RawImage:
        self.threads.add(threading.get_ident())
        self.grabs += 1
        height, width, _ = self._canvas.shape
        image = self._canvas.copy()
        if self.moving:
            x = self.grabs * 8 % (width - 40)
            image[height // 2 : height // 2 + 40, x : x + 40] = (30, 60, 200, 255)
        return RawImage(self.region, width, height, image.tobytes())

    @override
    def close(self) -> None:
        self.threads.add(threading.get_ident())
        self.closed = True

"""Cheap change detection on a small grayscale thumbnail."""

from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from PIL import Image

type Thumbnail = NDArray[np.int16]

REDUCE = 4  # Each thumbnail pixel averages a 4 x 4 block, so thin strokes still register.


def thumbnail(image: Image.Image) -> Thumbnail:
    return np.asarray(image.convert("L").reduce(REDUCE), dtype=np.int16)


class ChangeDetector:
    """Compares each image with the last *accepted* one, so slow drift adds up and is noticed.

    Differences too small to count at once are accepted after ``refresh_s``, so the buffer
    cannot stay slightly wrong forever.
    """

    def __init__(self, level: int = 8, min_pixels: int = 3, refresh_s: float = 1.0) -> None:
        self._level = level  # Brightness change, out of 255, for a thumbnail pixel to count.
        self._min_pixels = min_pixels
        self._refresh_s = refresh_s
        self._accepted: Thumbnail | None = None
        self._accepted_at = 0.0

    def changed(self, current: Thumbnail, now: float | None = None) -> bool:
        now = perf_counter() if now is None else now
        previous = self._accepted
        if previous is not None and previous.shape == current.shape:
            difference = np.abs(current - previous)
            if int(np.count_nonzero(difference >= self._level)) < self._min_pixels:
                waited = now - self._accepted_at >= self._refresh_s
                if not (waited and difference.any()):
                    return False
        self._accepted = current
        self._accepted_at = now
        return True

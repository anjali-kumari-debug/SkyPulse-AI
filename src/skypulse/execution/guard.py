"""Checks that the screen still shows what the model saw, at the place it wants to act."""

import numpy as np
from numpy.typing import NDArray

from skypulse.models import Action, Box, Click, Frame, PressKey, TypeText

MARGIN = 8  # Extra pixels around the target, so a small shift is noticed at its edges.
LEVEL = 16  # Brightness change, out of 255, for a pixel to count.
TOLERANCE = 0.002  # Share of pixels that may differ.


def _patch(frame: Frame, box: Box) -> NDArray[np.int16]:
    image = np.frombuffer(frame.pixels, dtype=np.uint8).reshape(frame.height, frame.width, 3)
    left = max(0, box.x_min * frame.width // 1000 - MARGIN)
    top = max(0, box.y_min * frame.height // 1000 - MARGIN)
    right = box.x_max * frame.width // 1000 + MARGIN
    bottom = box.y_max * frame.height // 1000 + MARGIN
    return image[top:bottom, left:right].astype(np.int16)


def still_valid(action: Action, seen: Frame, now: Frame) -> bool:
    """Changes elsewhere on screen are fine: only the target and the window matter."""
    if (seen.app_id, seen.window_id, seen.region) != (now.app_id, now.window_id, now.region):
        return False
    if isinstance(action, PressKey):
        # Keys have no bounding box. A visual focus change anywhere can redirect input.
        return (seen.width, seen.height, seen.pixels) == (now.width, now.height, now.pixels)
    if not isinstance(action, Click | TypeText):
        return True
    if (seen.width, seen.height) != (now.width, now.height):
        return False
    difference = np.abs(_patch(seen, action.box) - _patch(now, action.box)).max(axis=2)
    # A pale input against a nearly white background can move without any
    # pixel crossing LEVEL. Fail closed before sending text into a changed field.
    if isinstance(action, TypeText):
        return not difference.any()
    return int(np.count_nonzero(difference >= LEVEL)) <= TOLERANCE * difference.size

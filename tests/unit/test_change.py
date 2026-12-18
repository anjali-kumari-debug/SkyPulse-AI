import numpy as np
from PIL import Image

from skypulse.perception.change import ChangeDetector, thumbnail


def _image(*patches: tuple[int, int, int, int, int]) -> Image.Image:
    """White image with (x, y, width, height, brightness) patches."""
    pixels = np.full((300, 400), 255, dtype=np.uint8)
    for x, y, w, h, value in patches:
        pixels[y : y + h, x : x + w] = value
    return Image.fromarray(pixels).convert("RGB")


def test_first_image_then_identical_images() -> None:
    detector, image = ChangeDetector(), thumbnail(_image())
    assert detector.changed(image, now=0)
    assert not detector.changed(image, now=0.1)
    assert not detector.changed(image, now=100)  # Identical, however long it has been.


def test_small_real_changes_are_noticed() -> None:
    detector = ChangeDetector()
    detector.changed(thumbnail(_image()), now=0)
    assert detector.changed(thumbnail(_image((100, 100, 14, 14, 0))), now=0.1)  # Checkbox
    assert detector.changed(thumbnail(_image((100, 100, 14, 14, 0), (50, 50, 80, 1, 0))), now=0.2)


def test_moved_content_is_a_change_even_with_equal_brightness() -> None:
    detector = ChangeDetector()
    detector.changed(thumbnail(_image((100, 100, 60, 20, 0))), now=0)
    assert detector.changed(thumbnail(_image((104, 100, 60, 20, 0))), now=0.1)


def test_faint_noise_waits_for_the_refresh() -> None:
    detector = ChangeDetector(refresh_s=1)
    detector.changed(thumbnail(_image()), now=0)
    faint = thumbnail(_image((0, 0, 400, 300, 252)))
    assert not detector.changed(faint, now=0.5)
    assert detector.changed(faint, now=1.0)
    assert not detector.changed(faint, now=5)


def test_slow_drift_adds_up() -> None:
    detector = ChangeDetector(refresh_s=1000)
    steps = [thumbnail(_image((0, 0, 400, 300, 255 - i))) for i in range(9)]
    assert [detector.changed(s, now=i) for i, s in enumerate(steps)] == [True] + [False] * 7 + [
        True
    ]


def test_size_change_counts() -> None:
    detector = ChangeDetector()
    detector.changed(thumbnail(_image()), now=0)
    assert detector.changed(thumbnail(_image().resize((200, 150))), now=0.1)

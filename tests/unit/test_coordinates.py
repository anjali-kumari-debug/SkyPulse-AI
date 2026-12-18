import pytest
from PIL import Image

from skypulse.models import Box, Frame, Rect
from skypulse.perception.observer import to_frame
from skypulse.perception.source import RawImage
from tests.frames import SyntheticSource


def _frame(region: Rect, *, scale: int = 1, max_edge: int | None = None) -> Frame:
    raw: RawImage = SyntheticSource(region, scale=scale, moving=False).grab()
    image = Image.frombuffer("RGB", (raw.width, raw.height), raw.data, "raw", "BGRX", 0, 1)
    return to_frame(raw, image, 1, 1, max_edge)


OFFSET = Rect(x=-200, y=77, width=1470, height=956)  # A monitor to the left has negative x.


@pytest.mark.parametrize(
    ("scale", "max_edge", "size"),
    [
        (1, None, (1470, 956)),
        (2, None, (2940, 1912)),  # Retina pixels
        (2, 1470, (1470, 956)),
        (1, 1000, (1000, 650)),
        (2, 333, (333, 217)),
        (1, 5000, (1470, 956)),  # Never enlarged
    ],
)
def test_coordinates_survive_retina_and_resizing(
    scale: int, max_edge: int | None, size: tuple[int, int]
) -> None:
    frame = _frame(OFFSET, scale=scale, max_edge=max_edge)
    assert (frame.width, frame.height) == size
    assert frame.region == OFFSET
    assert frame.to_image((-200, 77))[0] in range(scale + 1)
    # A round trip may be off by at most one image pixel's width on screen.
    tolerance = max(1, -(-OFFSET.width // frame.width))
    for point in [(-200, 77), (0, 100), (535, 555), (1269, 1032)]:
        x, y = frame.to_screen(frame.to_image(point))
        assert abs(x - point[0]) <= tolerance and abs(y - point[1]) <= tolerance
        assert OFFSET.contains((x, y))


def test_every_image_pixel_maps_inside_the_region() -> None:
    frame = _frame(Rect(x=10, y=20, width=101, height=77), max_edge=64)
    for x in range(frame.width):
        assert frame.region.contains(frame.to_screen((x, 0)))
    for y in range(frame.height):
        assert frame.region.contains(frame.to_screen((0, y)))


def test_model_boxes_do_not_depend_on_image_size() -> None:
    box = Box(x_min=400, y_min=400, x_max=600, y_max=600)
    for scale, max_edge in [(1, None), (2, None), (1, 500)]:
        frame = _frame(OFFSET, scale=scale, max_edge=max_edge)
        target = frame.region.center_of(box)
        assert target == (535, 555)
        centre = frame.to_screen((frame.width // 2, frame.height // 2))
        assert abs(centre[0] - target[0]) <= 3 and abs(centre[1] - target[1]) <= 3


def test_points_outside_are_rejected() -> None:
    frame = _frame(OFFSET)
    for point in [(-201, 77), (1270, 77), (0, 1033)]:
        with pytest.raises(ValueError, match="outside"):
            frame.to_image(point)
    with pytest.raises(ValueError, match="outside"):
        frame.to_screen((1470, 0))


def test_fingerprint_follows_content() -> None:
    region = Rect(x=0, y=0, width=80, height=64)
    a, b = _frame(region), _frame(region)
    assert a.fingerprint == b.fingerprint
    changed = b.model_copy(update={"pixels": b"\x00" + b.pixels[1:]})
    assert Frame.model_validate(changed.model_dump()).fingerprint != a.fingerprint

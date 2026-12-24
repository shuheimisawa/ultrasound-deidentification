"""The fan: finding it in a picture, storing it, and the way from the picture to its beams."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ultrasound_deidentification._slicer.annotation_file import read_area
from ultrasound_deidentification._slicer.image_area import (
    CORNERS,
    SECOND,
    WINDOW,
    area_pixels,
    corners_to_fan,
    fan_corners,
    is_pointed,
    is_upside_down,
    on_one_fan,
    rectangle_corners,
    resized,
    turned_over,
    with_tip,
    with_wide_top,
)
from ultrasound_deidentification.geometry import Fan, fit_fan, read_fans, render_fan, to_beams, write_fans


def _synthetic_sector_image(shape: tuple[int, int] = (256, 320)) -> tuple[np.ndarray, Fan]:
    fan = Fan(
        apex_x=shape[1] / 2.0,
        apex_y=-20.0,
        angle_min=-math.radians(32),
        angle_max=math.radians(32),
        r_min=45.0,
        r_max=250.0,
    )
    mask = render_fan(fan, shape)
    rng = np.random.default_rng(123)
    speckle = rng.integers(70, 190, size=shape, dtype=np.uint8)
    image = np.where(mask, speckle, 0).astype(np.uint8)
    return image, fan


def test_fit_fan_recovers_sector_geometry() -> None:
    image, true_fan = _synthetic_sector_image()
    fitted = fit_fan(image)
    assert fitted is not None

    true_mask = render_fan(true_fan, image.shape)
    fit_mask = render_fan(fitted, image.shape)
    iou = (true_mask & fit_mask).sum() / (true_mask | fit_mask).sum()
    assert iou > 0.94
    assert abs(fitted.opening - true_fan.opening) < math.radians(4)


@pytest.mark.parametrize("shape", [(180, 240), (600, 800), (1200, 1600)])
@pytest.mark.parametrize("opening", [45, 75, 100])
def test_a_fan_that_starts_at_one_point_is_told_from_one_with_a_wide_top(shape, opening) -> None:
    (h, w), half = shape, math.radians(opening / 2)
    grain = np.random.default_rng(0).integers(60, 200, shape, dtype=np.uint8)
    for top in (
        0,
        0.18,
    ):  # share of the outer radius: 0 for the phased arrays of hearts, 0.18 and more for curved probes
        true = Fan(w / 2, 0.1 * h, -half, half, top * 0.85 * h, 0.85 * h)
        found = fit_fan(np.where(render_fan(true, shape), grain, 0).astype(np.uint8))
        assert abs(found.apex_x - true.apex_x) < 0.012 * h and abs(found.apex_y - true.apex_y) < 0.02 * h
        assert found.r_min == 0 if top == 0 else abs(found.r_min - true.r_min) < 0.03 * h


def test_a_fan_is_found_on_a_grey_screen() -> None:
    image, true_fan = _synthetic_sector_image()
    grey = np.where(render_fan(true_fan, image.shape), image, 46).astype(np.uint8)
    fitted = fit_fan(grey)
    assert fitted is not None and abs(fitted.opening - true_fan.opening) < math.radians(4)


def test_a_fan_half_hidden_by_shadow_is_found() -> None:
    image, true_fan = _synthetic_sector_image()
    ys, xs = np.mgrid[: image.shape[0], : image.shape[1]]
    angle = np.arctan2(xs - true_fan.apex_x, ys - true_fan.apex_y)
    image[angle < -math.radians(4)] = 0  # poor contact on the left: from there on, nothing is seen
    fitted = fit_fan(image)
    assert fitted is not None and abs(fitted.angle_min - true_fan.angle_min) < math.radians(4)


def test_fit_fan_returns_none_for_linear_probe() -> None:
    rng = np.random.default_rng(0)
    linear = rng.integers(80, 180, size=(256, 256), dtype=np.uint8)
    assert fit_fan(linear) is None


@pytest.mark.parametrize("degrees", [20, 90, 170, 180, 184, 205, 250])
def test_a_fan_of_any_opening_can_be_stored_and_moved(degrees, tmp_path) -> None:
    """Probes for the inside of the body see up to 180 degrees and more."""
    shape, half = (420, 640), math.radians(degrees / 2)
    fan = Fan(320, 190, -half + 0.05, half + 0.05, 30, 180)
    drawn = render_fan(fan, shape)
    write_fans(tmp_path / "fans.csv", {"a.png": fan})
    assert np.mean(render_fan(read_fans(tmp_path / "fans.csv")["a.png"], shape) != drawn) < 1e-3
    corners = fan_corners(fan)
    assert np.mean(render_fan(corners_to_fan(corners), shape) != drawn) < 1e-3
    whole = {name: (round(x), round(y)) for name, (x, y) in corners.items()}
    assert np.mean(render_fan(corners_to_fan(whole), shape) != drawn) < 0.02
    x, y = corners["lower_left"]
    moved = corners_to_fan(on_one_fan({**corners, "lower_left": (x + 5, y - 4)}, "left"))
    assert abs(moved.opening - fan.opening) < math.radians(5) and abs(moved.r_max - fan.r_max) < 8


def test_sides_that_meet_below_are_no_fan() -> None:
    corners = {"upper_left": (10, 10), "upper_right": (90, 10), "lower_left": (30, 80), "lower_right": (70, 80)}
    assert corners_to_fan(corners) is None


@pytest.mark.parametrize("degrees", [40, 90, 170, 205])
def test_a_fan_can_be_upside_down(degrees, tmp_path) -> None:
    shape, half = (420, 640), math.radians(degrees / 2)
    upright = fan_corners(Fan(320, 190, -half + 0.05, half + 0.05, 30, 180))
    corners = turned_over(upright, (shape[0] - 1) / 2)
    drawn = area_pixels(upright, shape)[::-1]
    assert is_upside_down(corners) and not is_upside_down(upright)
    assert np.array_equal(area_pixels(corners, shape), drawn)
    back = turned_over(corners, (shape[0] - 1) / 2)
    assert all(back[name] == pytest.approx(upright[name]) for name in CORNERS)
    # What can be done with an upright fan
    fan = corners_to_fan(corners)
    write_fans(tmp_path / "fans.csv", {"a.png": fan})
    assert np.mean(render_fan(read_fans(tmp_path / "fans.csv")["a.png"], shape) != drawn) < 1e-3
    as_slicer_ultrasound_writes_it = {
        "mask_type": "fan",
        "angle1": 90 - math.degrees(fan.angle_min),
        "angle2": 90 - math.degrees(fan.angle_max),
        "center_rows_px": round(fan.apex_y),
        "center_cols_px": round(fan.apex_x),
        "radius1": round(fan.r_min),
        "radius2": round(fan.r_max),
        "image_size_rows": shape[0],
        "image_size_cols": shape[1],
    }
    (tmp_path / "a.json").write_text(json.dumps(as_slicer_ultrasound_writes_it), encoding="utf-8")
    assert is_upside_down(area := read_area(tmp_path / "a.dcm", shape))
    assert np.mean(area_pixels(area, shape) != drawn) < 0.02  # there, everything is in whole pixels
    x, y = corners["lower_left"]
    moved = on_one_fan({**corners, "lower_left": (x - 5, y + 4)}, "left")
    assert is_upside_down(moved) and abs(corners_to_fan(moved).r_max - fan.r_max) < 8
    pointed = with_tip(corners)
    assert not is_pointed(corners, shape) and is_pointed(pointed, shape) and is_upside_down(with_wide_top(pointed))
    rows, columns = np.mgrid[: shape[0], : shape[1]]
    picture = (127 + 100 * np.sin(columns / 25) * np.cos(rows / 25)).astype(np.uint8) * drawn
    beams = to_beams(picture, fan, 256)
    assert beams[:20].mean() > 0  # the first rows are those at the probe
    near = picture[round(fan.apex_y - fan.r_min) - 3, round(fan.apex_x)]
    assert abs(int(beams[1 + round(3 / (fan.r_max - fan.r_min) * 256), beams.shape[1] // 2]) - int(near)) < 25


def test_two_pictures_are_the_same_shape_twice() -> None:
    shape = (300, 600)
    first = fan_corners(Fan(150, 20, math.radians(-40), math.radians(40), 40, 220))
    corners = {**first, SECOND: (290, 0)}
    both = area_pixels(corners, shape)
    assert np.array_equal(both[:, 10:290], both[:, 300:580])
    # Where they meet, each of them has the same room
    wide = {**fan_corners(Fan(150, 20, math.radians(-80), math.radians(80), 40, 220)), SECOND: (290, 0)}
    each = area_pixels(wide, shape)
    assert np.array_equal(each[:, 10:290], each[:, 300:580]) and each[100, 5:586].all() and not each[:, :5].any()
    cut = {**corners, **dict(zip(WINDOW, ((0, 0), (600, 200))))}
    assert np.array_equal(area_pixels(cut, shape), both & (np.arange(300)[:, None] <= 200))
    boxes = {**rectangle_corners(20, 30, 200, 250), SECOND: (300, 10)}
    assert area_pixels(boxes, shape).sum() == 2 * 181 * 221
    turned = area_pixels(turned_over(boxes, 149.5), shape)
    assert np.array_equal(turned, area_pixels(boxes, shape)[::-1])


def test_an_area_keeps_its_place_when_the_picture_is_resized() -> None:
    corners = {**fan_corners(Fan(150, 20, math.radians(-40), math.radians(40), 40, 220)), SECOND: (290, 0)}
    large = resized(corners, (300, 600), (900, 1800))
    assert np.mean(area_pixels(large, (900, 1800))[1::3, 1::3] != area_pixels(corners, (300, 600))) < 1e-3
    back = resized(large, (900, 1800), (300, 600))
    assert all(back[name] == pytest.approx(corners[name]) for name in (*CORNERS, SECOND))

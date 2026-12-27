"""The upper border of a region: what lies directly below the probe stays, such as the tip of a sector or the pleura."""

from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from test_find_area import CURVED, SCREEN, SHAPES, on_screen
from ultrasound_deidentification import find_area, search
from ultrasound_deidentification._slicer.image_area import (
    SECOND,
    STRETCH,
    area_pixels,
    fan_corners,
    rectangle_corners,
    turned_over,
    with_tip,
)
from ultrasound_deidentification.geometry import render_fan
from ultrasound_deidentification.whole_top import with_whole_top

MIDDLE = (SCREEN[0] - 1) / 2


def top_of(area: np.ndarray, rows: int = 40) -> np.ndarray:
    first = np.flatnonzero(area.any(axis=1))[0]
    return area & (np.arange(len(area))[:, None] < first + rows)


def kept(corners, truth: np.ndarray) -> float:
    """The share of the first rows of the scan that is in the region."""
    top = top_of(truth)
    return float(area_pixels(corners, truth.shape)[top].mean())


def too_low(name: str, by: int = 5):
    """The corners of a fan whose region begins a few pixels too low, as from a coarse map."""
    fan = SHAPES[name]
    if fan.r_min:
        return fan_corners(replace(fan, r_min=fan.r_min + by))
    return with_tip(fan_corners(replace(fan, apex_y=fan.apex_y + by)))


@pytest.mark.parametrize("name", SHAPES)
def test_the_tip_of_a_scan_stays(name):
    fan = SHAPES[name]
    below_the_probe = render_fan(replace(fan, r_max=fan.r_min + 40), SCREEN)
    before = too_low(name)
    after = with_whole_top(before, on_screen(fan))
    lost, now = (float(area_pixels(corners, SCREEN)[below_the_probe].mean()) for corners in (before, after))
    assert lost < 0.95 and now > 0.985
    assert not (area_pixels(before, SCREEN) & ~area_pixels(after, SCREEN))[: SCREEN[0] // 2].any()


def test_the_tip_stays_if_the_picture_is_upside_down():
    truth, picture = render_fan(CURVED, SCREEN)[::-1], on_screen(CURVED)[::-1].copy()
    after = with_whole_top(turned_over(too_low("curved"), MIDDLE), picture)
    assert kept(turned_over(after, MIDDLE), truth[::-1]) > 0.985


def test_the_first_millimeters_of_a_linear_probe_stay():
    picture = np.zeros(SCREEN, np.uint8)
    picture[60:400, 150:500] = 120
    after = with_whole_top(rectangle_corners(150, 65, 499, 399), picture)
    assert after["upper_left"] == (150, 60) and after["lower_right"] == (499, 399)


def test_a_curved_border_does_not_cut_into_a_scan_that_begins_with_a_straight_line():
    """A linear probe that steers its beams to the sides, or a curved one whose upper end the scanner has cut off."""
    truth = render_fan(replace(CURVED, r_min=80), SCREEN) & (np.arange(SCREEN[0])[:, None] >= 96)
    picture = np.where(truth, 120, 0).astype(np.uint8)
    before = fan_corners(replace(CURVED, r_min=125))
    assert kept(before, truth) < 0.97 and kept(with_whole_top(before, picture), truth) > 0.985


def test_of_two_pictures_the_brighter_one_shows_where_both_begin():
    fan = replace(CURVED, apex_x=160, angle_min=math.radians(-20), angle_max=math.radians(20))
    right = render_fan(replace(fan, apex_x=480), SCREEN)
    picture = np.where(right, 120, 0).astype(np.uint8)
    before = fan_corners(replace(fan, r_min=fan.r_min + 5)) | {SECOND: (320.0, 0.0)}
    after = with_whole_top(before, picture)
    assert after[SECOND] == (320.0, 0.0) and kept(after, right | render_fan(fan, SCREEN)) > 0.985


def test_a_stretched_file_keeps_its_tip_and_its_stretch():
    size = (480, SCREEN[0])
    truth = cv2.resize(render_fan(CURVED, SCREEN).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    before = {name: ((x + 0.5) * 0.75 - 0.5, y) for name, (x, y) in too_low("curved").items()} | {STRETCH: (0.75, 1.0)}
    after = with_whole_top(before, np.where(truth, 120, 0).astype(np.uint8))
    assert after[STRETCH] == (0.75, 1.0) and kept(after, truth) > 0.98


@pytest.mark.parametrize("name", ["curved", "pointed"])
def test_text_above_the_scan_does_not_get_into_the_region(name):
    """Between a line of text and the scan it is black. Text that touches the scan is found by the search for text."""
    picture, fan = on_screen(SHAPES[name]), SHAPES[name]
    first = np.flatnonzero(render_fan(fan, SCREEN).any(axis=1))[0]
    before = picture.copy()
    cv2.putText(picture, "SMITH JOHN 1901", (230, int(first) - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 230, 2, cv2.LINE_AA)
    text = picture != before
    after = area_pixels(with_whole_top(too_low(name), picture), SCREEN)
    assert text.any() and (after & text).sum() < 0.03 * text.sum()


@pytest.mark.parametrize("name", SHAPES)
def test_a_region_that_is_right_stays_as_it_is(name):
    corners = too_low(name, by=0)
    after = area_pixels(with_whole_top(corners, on_screen(SHAPES[name])), SCREEN)
    assert not find_area.are_apart(after, render_fan(SHAPES[name], SCREEN))


def test_where_everything_is_bright_the_border_stays():
    """Without a visible end of the scan, the program cannot know where it is. A person has to say it."""
    bright = np.full(SCREEN, 200, np.uint8)
    for corners in (too_low("curved"), too_low("pointed"), rectangle_corners(150, 65, 499, 399)):
        assert np.array_equal(area_pixels(with_whole_top(corners, bright), SCREEN), area_pixels(corners, SCREEN))


def test_nothing_is_proposed_where_nothing_was_found():
    assert with_whole_top(None, np.zeros(SCREEN, np.uint8)) is None


def test_what_an_earlier_version_found_is_searched_again(monkeypatch, tmp_path):
    now, other = search.fingerprint(), tmp_path / "whole_top.py"
    other.write_text("another version")
    monkeypatch.setattr(search.whole_top, "__file__", str(other))
    assert search.fingerprint() != now

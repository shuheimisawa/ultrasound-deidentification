"""Two pictures beside each other on one screen, and pictures with the probe at the lower end."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from test_find_area import CURVED, SCREEN, SHAPES, as_map, is_right
from ultrasound_deidentification import find_area
from ultrasound_deidentification._slicer.image_area import SECOND, is_upside_down
from ultrasound_deidentification.deidentify import (
    APPROVED,
    FAN,
    POINTED,
    RECTANGLE,
    TO_REVIEW,
    WHOLE,
    Session,
    load_files,
)
from ultrasound_deidentification.files import read_pixels
from ultrasound_deidentification.find_area import by_network
from ultrasound_deidentification.fit_area import fit_area, fit_pair
from ultrasound_deidentification.geometry import Fan, read_fans, render_fan


def beside_each_other(opening: float = 150, below: float = 480) -> np.ndarray:
    """The area of two fans that share a screen. The right one is dark from the row `below` on."""
    both = np.zeros(SCREEN, bool)
    for middle in (160, 480):
        half = math.radians(opening / 2)
        both |= render_fan(Fan(middle, 10, -half, half, 60, 330), SCREEN) & (abs(np.arange(SCREEN[1]) - middle) <= 160)
    both[:, 480:] &= np.arange(SCREEN[0])[:, None] < below
    return both


def tissue_in(area: np.ndarray) -> np.ndarray:
    tissue = cv2.GaussianBlur(np.random.default_rng(1).normal(120, 90, SCREEN).astype(np.float32), (0, 0), 1.5)
    return np.where(area, np.clip(tissue + 40, 20, 250), 0).astype(np.uint8)


@pytest.mark.parametrize("opening", [60, 100, 150])
def test_a_perfect_map_of_two_pictures_gives_both_back(opening):
    truth = beside_each_other(opening)
    corners, fit = fit_pair(as_map(truth), SCREEN)
    assert is_right(corners, truth) and fit > 0.97
    assert corners[SECOND] == pytest.approx((320, 0), abs=3)
    assert fit > fit_area(as_map(truth), SCREEN)[1] + 0.003


def test_what_is_dark_in_one_of_two_pictures_is_seen_in_the_other():
    corners, _ = fit_pair(as_map(beside_each_other(below=280)), SCREEN)
    assert is_right(corners, beside_each_other())


@pytest.mark.parametrize("name", ["curved", "pointed", "very wide"])
def test_one_picture_is_not_taken_for_two(name):
    level = as_map(render_fan(SHAPES[name], SCREEN))
    assert fit_pair(level, SCREEN)[1] <= fit_area(level, SCREEN)[1] + 0.003


LAYOUTS = {"plain": (False, False), "upside down": (True, False), "two": (False, True), "two upside down": (True, True)}


def screen_with(upside_down: bool, two: bool) -> tuple[np.ndarray, np.ndarray]:
    truth = beside_each_other(100) if two else render_fan(CURVED, SCREEN)
    truth = truth[::-1] if upside_down else truth
    return tissue_in(truth), truth


@pytest.mark.parametrize("layout", ["plain", "upside down", "two"])
def test_how_the_picture_lies_on_the_screen_is_recognised(layout):
    screen, truth = screen_with(*LAYOUTS[layout])
    corners = by_network(screen)
    assert is_right(corners, truth)
    assert (is_upside_down(corners), SECOND in corners) == LAYOUTS[layout]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_person_who_tells_the_layout_gets_the_area(layout):
    screen, truth = screen_with(*LAYOUTS[layout])
    corners = find_area.in_layout(screen, *LAYOUTS[layout])
    assert is_right(corners, truth)
    assert (is_upside_down(corners), SECOND in corners) == LAYOUTS[layout]


def test_the_other_picture_is_added_although_it_is_still_black():
    truth = beside_each_other(100)
    screen = tissue_in(truth)
    screen[:, 320:] = 0  # the contrast agent has not arrived yet
    assert is_right(by_network(screen), truth)


def test_the_line_between_two_pictures_is_seen_if_the_file_cuts_off_the_left_one():
    truth = beside_each_other(100)[:, 40:]
    assert is_right(by_network(tissue_in(beside_each_other(100))[:, 40:]), truth)


@pytest.mark.parametrize("name", ["curved", "pointed"])
def test_a_single_picture_beside_an_empty_half_stays_single(name):
    screen = np.zeros(SCREEN, np.uint8)
    fan = cv2.resize(render_fan(SHAPES[name], SCREEN).astype(np.uint8), (320, 240)) > 0
    screen[120:360, 10:330] = tissue_in(np.pad(fan, ((0, 240), (0, 320))))[:240, :320]
    assert SECOND not in (by_network(screen) or {})


def test_a_person_can_ask_for_a_layout_that_is_not_there():
    assert find_area.in_layout(np.zeros(SCREEN, np.uint8), True, True) is None


# What a person can do about it


def opened(folder: Path, layout: str) -> tuple[Session, np.ndarray]:
    screen, truth = screen_with(*LAYOUTS[layout])
    (folder / "scans").mkdir(parents=True)
    cv2.imwrite(str(folder / "scans" / "a.png"), screen)
    return load_files(folder / "scans"), truth


@pytest.mark.parametrize("layout", ["upside down", "two"])
def test_the_area_reaches_the_copy_and_the_next_start(layout, tmp_path):
    session, truth = opened(tmp_path, layout)
    item = session.items[0]
    assert is_right(item.corners, truth) and (item.upside_down, item.has_two) == LAYOUTS[layout]
    session.approve(0)
    session.remember_decisions()
    done = session.export(tmp_path / "clean")
    kept = read_pixels(next(done.out_dir.rglob("*.png"))).frames[0]
    assert not kept[~item.keep].any() and (kept[item.keep] > 0).mean() > 0.95
    fans = read_fans(done.out_dir / "fans.csv")
    if layout == "two":  # there is not one place from which all beams start
        assert not fans and item.fan is None
    else:
        assert np.mean(render_fan(next(iter(fans.values())), SCREEN) != truth) < 0.02
    again = load_files(tmp_path / "scans")
    again.remember_decisions()
    assert again.items[0].status == APPROVED and again.items[0].corners == item.corners


def test_a_person_can_say_how_the_picture_lies_on_the_screen(tmp_path):
    session, truth = opened(tmp_path, "two upside down")
    item = session.items[0]
    for layout in LAYOUTS.values():
        if (item.upside_down, item.has_two) == layout:
            continue
        session.approve(0)
        session.set_layout(0, *layout)
        assert (item.upside_down, item.has_two) == layout and item.status == TO_REVIEW
    assert is_right(item.corners, truth)
    session.approve(0)
    session.set_layout(0, *LAYOUTS["two upside down"])  # nothing changes, so nobody has to look again
    assert item.status == APPROVED


@pytest.mark.parametrize("before", [FAN, POINTED, RECTANGLE, WHOLE])
@pytest.mark.parametrize("layout", ["upside down", "two", "two upside down"])
def test_without_a_proposal_the_present_area_is_turned_or_divided(before, layout, tmp_path, monkeypatch):
    session, _ = opened(tmp_path, "plain")
    item = session.items[0]
    session.set_shape(0, before)
    area, (upside_down, two) = item.keep, LAYOUTS[layout]
    monkeypatch.setattr("ultrasound_deidentification.session.in_layout", lambda *_: None)
    session.set_layout(0, upside_down, two)
    assert (item.upside_down, item.has_two) == (upside_down, two)
    rows, columns = np.flatnonzero(item.keep.any(1)), np.flatnonzero(item.keep.any(0))
    there = np.flatnonzero(area.any(1)), np.flatnonzero(area.any(0))
    # It fills about the same room, so that a person has little to move
    assert abs(rows[0] - there[0][0]) < 60 and abs(rows[-1] - there[0][-1]) < 60
    assert abs(columns[0] - there[1][0]) < 20 and abs(columns[-1] - there[1][-1]) < 20
    session.set_layout(0, False, False)
    assert not item.upside_down and not item.has_two and item.keep.any()


def test_both_pictures_change_together(tmp_path):
    session, _ = opened(tmp_path, "two")
    item = session.items[0]
    x, y = item.corners["lower_left"]
    session.set_corners(0, item.moved("lower_left", x + 12, y - 8))
    assert item.has_two and np.mean(item.keep[:, 5:315] != item.keep[:, 325:635]) < 0.01
    right, top = item.corners["upper_right"]
    session.set_corners(0, item.moved(SECOND, right + 330, top + 4))
    assert item.corners[SECOND] == pytest.approx((330, 4)) and item.corners["upper_right"] == (right, top)
    for shape in (POINTED, FAN, RECTANGLE):
        session.set_shape(0, shape)
        assert item.area_shape == shape and item.has_two
    left, top = item.corners["upper_left"]
    session.set_corners(0, item.moved("upper_left", left + 15, top + 10))
    assert item.area_shape == RECTANGLE and item.has_two and item.corners["upper_left"] == (left + 15, top + 10)
    session.set_shape(0, WHOLE)
    assert not item.has_two and item.keep.mean() > 0.95

"""Finding the ultrasound picture on a screen, and what the program proposes to a person."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

import synthetic
from ultrasound_deidentification import find_area, text_search
from ultrasound_deidentification._slicer.image_area import (
    STRETCH,
    WINDOW,
    Corners,
    area_pixels,
    corners_to_fan,
    is_cut_off,
    on_one_fan,
    rectangle_corners,
    resized,
    turned_over,
)
from ultrasound_deidentification.deidentify import (
    APPROVED,
    FAN,
    NO_REGION_NETWORK,
    NO_TEXT_NETWORK,
    POINTED,
    RECTANGLE,
    TO_REVIEW,
    WHOLE,
    load_files,
)
from ultrasound_deidentification.files import DataError
from ultrasound_deidentification.find_area import MODEL, are_apart, by_network
from ultrasound_deidentification.fit_area import fit_area
from ultrasound_deidentification.geometry import Fan, render_fan
from ultrasound_deidentification.item import CHOOSE, FAILED
from ultrasound_deidentification.session import DECISIONS_FILE
from ultrasound_deidentification.who_is_who import PRIVATE_FOLDER

SCREEN = (480, 640)
CURVED = Fan(320, -20, math.radians(-32), math.radians(32), 110, 440)
SHAPES = {
    "curved": CURVED,
    "pointed": Fan(300, 40, math.radians(-42), math.radians(42), 0, 400),
    "very wide": Fan(320, 60, math.radians(-85), math.radians(85), 70, 330),
    "half a circle": Fan(320, 100, math.radians(-90), math.radians(90), 40, 300),
    "more than half a circle": Fan(320, 120, math.radians(-103), math.radians(100), 40, 300),
    "steered": Fan(320, -700, math.radians(-10), math.radians(10), 760, 1130),
}


def on_screen(fan: Fan, dark: float = 0) -> np.ndarray:
    """A made-up screen (H, W) with a menu. `dark`: the share of the beams on the left that show little or nothing, as
    where the probe loses contact with the skin."""
    tissue = cv2.GaussianBlur(np.random.default_rng(0).normal(120, 90, SCREEN).astype(np.float32), (0, 0), 1.5)
    screen = np.where(render_fan(fan, SCREEN), np.clip(tissue + 40, 20, 250), 0).astype(np.uint8)
    if dark:
        y, x = np.indices(SCREEN)
        beam = (np.arctan2(x - fan.apex_x, y - fan.apex_y) - fan.angle_min) / fan.opening
        screen = (screen * np.clip((beam - dark) / 0.1 + 0.5, 0, 1)).astype(np.uint8)
    for i, text in enumerate(("SCANNER A", "Gain 50", "Depth 14", "MI 1.1")):
        cv2.putText(screen, text, (5, 20 + 90 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 200, 1, cv2.LINE_AA)
    return screen


def as_map(area: np.ndarray) -> np.ndarray:
    """What a perfect network would say about an area."""
    return cv2.resize(area.astype(np.float32), (256, 192), interpolation=cv2.INTER_AREA)


def perfect_map(area: np.ndarray) -> np.ndarray:
    """The same for a picture of any size, as `find_area.area_map` returns it."""
    scale = find_area.SIDE / max(area.shape)
    return cv2.resize(area.astype(np.float32), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def is_right(corners: Corners | None, truth: np.ndarray) -> bool:
    return not are_apart(area_pixels(corners, truth.shape), truth)


# The search


@pytest.mark.parametrize(
    "scan", [synthetic.heart, synthetic.gallbladder, synthetic.breast_lesion], ids=lambda f: f.__name__
)
def test_the_area_of_a_made_up_scan_is_proposed(scan, tmp_path):
    made = scan(2) if scan is synthetic.heart else scan()
    cv2.imwrite(str(tmp_path / "a.png"), made.frames.max(axis=0))
    [item] = load_files(tmp_path).items
    assert not item.undecided and is_right(item.corners, made.picture)


@pytest.mark.parametrize("page", ["black", "grey", "text"])
def test_a_screen_without_ultrasound_has_no_area(page):
    screen = np.full(SCREEN, 60 if page == "grey" else 0, np.uint8)
    for line in range(20) if page == "text" else ():
        words = f"BPD {line}.3 mm   HC 21{line} mm"
        cv2.putText(screen, words, (40, 40 + 21 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 220)
    assert by_network(screen) is None


@pytest.mark.parametrize("shape", [(1, 1), (1, 900), (900, 1), (7, 9), (2000, 1500)])
def test_no_picture_is_too_small_or_too_large(shape):
    for picture in (np.zeros(shape, np.uint8), np.random.default_rng(0).integers(0, 256, shape, np.uint8)):
        corners = by_network(picture)
        assert corners is None or np.isfinite(list(corners.values())).all()
        corners, _ = find_area.by_rules(picture[None], picture, {})  # a line of 900 pixels once ended the search
        assert corners is None or np.isfinite(list(corners.values())).all()


def test_the_network_is_the_one_that_is_described():
    described = MODEL.with_name("README.md").read_text(encoding="utf-8")
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() in described


# From what the network has coloured to a shape


@pytest.mark.parametrize("name", SHAPES)
def test_a_perfect_map_gives_the_fan_back(name):
    truth = render_fan(SHAPES[name], SCREEN)
    corners, fit = fit_area(as_map(truth), SCREEN)
    assert is_right(corners, truth) and fit > 0.98
    assert (corners["upper_left"] == corners["upper_right"]) == (name == "pointed")


@pytest.mark.parametrize("sides", [(150, 50, 499, 374), (0, 0, 639, 479)], ids=["a part", "all of it"])
def test_a_perfect_map_gives_the_rectangle_back(sides):
    rectangle = rectangle_corners(*sides)
    corners, fit = fit_area(as_map(area_pixels(rectangle, SCREEN)), SCREEN)
    assert np.allclose(list(corners.values()), list(rectangle.values()), atol=2) and fit > 0.98
    assert corners["upper_left"][0] == corners["lower_left"][0]


def test_behind_a_flat_cut_the_fan_goes_on():
    truth = render_fan(CURVED, SCREEN)
    cut = truth.copy()
    cut[390:] = False  # the scanner shows nothing further down
    area = area_pixels(fit_area(as_map(cut), SCREEN)[0], SCREEN)
    assert (cut & ~area).mean() < 0.002  # nothing of the picture is lost, as it would be with a round end above the cut
    assert (area & ~truth).mean() < 0.01


@pytest.mark.parametrize("degrees", [80, 88, 97])
def test_a_wide_fan_is_found_although_the_file_ends_beside_it(degrees):
    """The sides are then too short to say much. The area once collapsed to a line in such scans of the cervix."""
    fan = Fan(320, 60, math.radians(-degrees), math.radians(degrees), 45, 340)
    truth = render_fan(fan, SCREEN)
    truth[:, :100] = truth[:, 540:] = False
    corners, _ = fit_area(as_map(truth), SCREEN)
    area = area_pixels(corners, SCREEN)
    area[:, :100] = area[:, 540:] = False  # black there, whatever the area is
    assert not are_apart(area, truth)


WIDE = Fan(320, 60, math.radians(-94), math.radians(94), 45, 340)


@pytest.mark.parametrize("sides", [(70, 570), (100, 639), (0, 540)], ids=["both", "left", "right"])
def test_the_area_ends_where_the_scanner_has_cut_the_fan_off(sides):
    left, right = sides
    truth = render_fan(WIDE, SCREEN)
    truth[:, :left] = truth[:, right + 1 :] = False
    corners, _ = fit_area(as_map(truth), SCREEN)
    assert is_cut_off(corners) and is_right(corners, truth)
    (first, top), (last, bottom) = (corners[name] for name in WINDOW)
    assert (first, last) == pytest.approx(sides, abs=2.5) and (top, bottom) == pytest.approx((0, 479))
    assert np.degrees(corners_to_fan(corners).opening) == pytest.approx(188, abs=4)  # the fan itself is still known


@pytest.mark.parametrize("name", SHAPES)
def test_a_whole_fan_is_not_cut_off(name):
    truth = as_map(render_fan(SHAPES[name], SCREEN))
    assert not is_cut_off(fit_area(truth, SCREEN)[0])
    dented = truth.copy()
    dented[60:75, :90] = 0  # a shadow at the side, or a label
    assert not is_cut_off(fit_area(dented, SCREEN)[0])


def test_one_side_that_the_scanner_has_cut_off_tells_where_the_other_one_is():
    """A scale stands beside the picture there, and the network has taken some of it for tissue."""
    truth, whole = render_fan(WIDE, SCREEN), render_fan(WIDE, SCREEN)
    truth[:, :70] = truth[:, 571:] = False
    rows, columns = np.indices(SCREEN)
    seen = truth | whole & (columns > 570) & (columns < 590 + 15 * np.sin(rows / 15))
    screen = np.where(truth, 110, 0).astype(np.uint8)
    screen[80:330:20, 575:590] = screen[80:330, 590:596] = 200
    assert not is_right(fit_area(as_map(seen), SCREEN)[0], truth)
    assert is_right(fit_area(as_map(seen), SCREEN, screen)[0], truth)


@pytest.mark.parametrize(("lost", "found"), [(3, 75), (5, 75), (15, 60)])
def test_the_dark_side_of_a_fan_is_as_far_out_as_the_side_that_can_be_seen(lost, found):
    """`lost`: degrees at the right side that the network leaves out. If they are many, the fan is really uneven."""
    half = math.radians(75)
    truth = render_fan(Fan(320, 60, -half, half, 60, 340), SCREEN)
    seen = render_fan(Fan(320, 60, -half, half - math.radians(lost), 60, 340), SCREEN)
    rows, columns = np.indices(SCREEN)
    from_side = np.degrees(half - np.arctan2(columns - 320, rows - 60))
    dark = np.where(truth, 110 * np.clip(from_side / 25, 0, 1) ** 6, 0)  # the probe does not touch the skin there
    for picture, right in ((dark, found), (np.where(seen, 110, 0), 75 - lost)):  # in the second one, the side is seen
        fan = corners_to_fan(fit_area(as_map(seen), SCREEN, picture.astype(np.uint8))[0])
        assert np.degrees((-fan.angle_min, fan.angle_max)) == pytest.approx((75, right), abs=1)


@pytest.mark.parametrize("turned", [-1, 1], ids=["left", "right"])
def test_a_sector_whose_beams_are_steered_to_one_side_is_followed(turned):
    sides = sorted((math.radians(44 * turned), math.radians(-14 * turned)))
    truth = render_fan(Fan(320, 60, *sides, 4, 390), SCREEN)
    seen = as_map(truth)
    ends = slice(96, 104) if turned > 0 else slice(152, 160)  # the network has taken a bit of the scale for tissue
    seen[110:150, ends] = 1
    corners, _ = fit_area(seen, SCREEN)
    assert is_right(corners, truth)


def test_one_picture_at_the_border_of_the_file_is_not_taken_for_two(monkeypatch):
    """The left side is cut off there, and the screen beside it is black. So it could be the left one of two."""
    truth = render_fan(Fan(165, -200, math.radians(-32), math.radians(32), 220, 650), SCREEN)
    monkeypatch.setattr(find_area, "area_map", lambda picture: (perfect_map(picture > 0), 1.0))
    assert is_right(find_area.by_network(np.where(truth, 110, 0).astype(np.uint8)), truth)


def test_two_pictures_whose_sides_meet_nowhere_do_not_stop_the_search(monkeypatch):
    """Such a file was called damaged, and nobody could review it."""
    truth = render_fan(Fan(165, -200, math.radians(-32), math.radians(32), 220, 650), SCREEN)
    parallel = {"upper_left": (9, 9), "upper_right": (90, 9), "lower_left": (9, 200), "lower_right": (90, 200)}
    assert corners_to_fan(parallel) is None
    monkeypatch.setattr(find_area, "area_map", lambda picture: (perfect_map(picture > 0), 0.4))  # it is not sure
    monkeypatch.setattr(find_area, "fit_pair", lambda *_: (parallel | {find_area.SECOND: (120.0, 0.0)}, 2.0))
    assert find_area.by_network(np.where(truth, 110, 0).astype(np.uint8)) != parallel


@pytest.mark.parametrize("thickness", [2, 3, 5])
def test_a_map_of_nothing_but_a_thin_line_does_not_stop_the_search(thickness):
    # As of a scan that is black below the skin. Its file has to reach the person who chooses the area
    y, x = np.mgrid[:192, :256]
    angle, distance = np.arctan2(x - 128, y + 300), np.hypot(x - 128, y + 300)
    line = (np.abs(distance - 400) < thickness / 2) & (angle > -0.3) & (angle < 0.2)
    fit_area(line.astype(np.float32), line.shape, np.full(line.shape, 90, np.uint8))


@pytest.mark.parametrize("name", ["curved", "pointed", "very wide"])
@pytest.mark.parametrize("width", [0.56, 0.75, 0.9, 1.25])
def test_the_arcs_of_a_stretched_file_are_followed(name, width):
    shape = SCREEN[0], round(SCREEN[1] * width)
    truth = cv2.resize(render_fan(SHAPES[name], SCREEN).astype(np.uint8), shape[::-1], interpolation=cv2.INTER_AREA) > 0
    level = cv2.resize(truth.astype(np.float32), (round(192 * shape[1] / shape[0]), 192), interpolation=cv2.INTER_AREA)
    corners, _ = fit_area(level, shape)
    assert corners[STRETCH][0] == pytest.approx(width, abs=0.03)
    assert is_right(corners, truth)
    assert not is_right({key: value for key, value in corners.items() if key != STRETCH}, truth)  # circles do not suit


def test_a_file_that_was_not_stretched_has_circles():
    for fan in SHAPES.values():
        assert STRETCH not in fit_area(as_map(render_fan(fan, SCREEN)), SCREEN)[0]


def test_a_stretched_fan_stays_stretched_whatever_happens_to_it():
    truth = render_fan(CURVED, SCREEN, 0.8)
    corners, _ = fit_area(as_map(truth), SCREEN)
    assert is_right(resized(corners, SCREEN, (960, 1280)), cv2.resize(truth.astype(np.uint8), (1280, 960)) > 0)
    assert is_right(resized(corners, SCREEN, (480, 800)), cv2.resize(truth.astype(np.uint8), (800, 480)) > 0)
    assert is_right(turned_over(corners, (SCREEN[0] - 1) / 2), truth[::-1])
    moved = on_one_fan(corners | {"lower_left": tuple(value - 15 for value in corners["lower_left"])}, "left")
    left, right = (np.array(moved[f"lower_{side}"]) / (moved[STRETCH][0], 1) for side in ("left", "right"))
    tip = corners_to_fan({key: (x / moved[STRETCH][0], y) for key, (x, y) in moved.items() if key != STRETCH})
    ends = [math.dist(end, (tip.apex_x, tip.apex_y)) for end in (left, right)]
    assert ends[0] == pytest.approx(ends[1])  # both ends of the far arc are still equally far from the tip


@pytest.mark.parametrize(
    ("below", "sides", "whole"),
    [(0, 0, True), (7, 0, True), (9, 0, False), ("text", 0, False), (0, 40, False)],
    ids=["black", "nearly black", "gray", "text", "not as wide as the file"],
)
def test_the_black_end_of_a_picture_that_fills_the_file_stays(below, sides, whole):
    picture = np.zeros((400, 500), np.uint8)
    picture[:300, sides : 500 - sides] = 120
    if below == "text":
        cv2.putText(picture, "Gain 50", (30, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 120, 1, cv2.LINE_AA)
    else:
        picture[300:, ::7] = below
    corners = rectangle_corners(sides, 0, 499 - sides, 299)
    assert find_area._to_the_end(corners, picture) == (rectangle_corners(0, 0, 499, 399) if whole else corners)


def test_the_rules_have_their_turn_if_four_corners_cannot_tell_what_the_network_saw(monkeypatch):
    seen = np.zeros((192, 256), np.float32)
    seen[90:102] = seen[:, 122:134] = 1  # a cross
    monkeypatch.setattr(find_area, "area_map", lambda picture: (seen, 1.0))
    assert by_network(np.zeros(SCREEN, np.uint8)) is None


def test_the_rules_must_not_leave_out_what_the_network_has_coloured(monkeypatch):
    scan = render_fan(Fan(320, 20, math.radians(-40), math.radians(40), 0, 130), SCREEN)
    curve = area_pixels(rectangle_corners(40, 220, 599, 439), SCREEN)  # a Doppler curve, brighter than the small scan
    noise = np.random.default_rng(0).normal(0, 20, SCREEN)
    screen = np.clip(np.where(scan, 60 + noise, np.where(curve, 170 + noise, 0)), 0, 255).astype(np.uint8)

    def proposed(seen: np.ndarray, sure: float) -> Corners | None:
        monkeypatch.setattr(find_area, "area_map", lambda picture: (perfect_map(seen), sure))
        assert by_network(screen) is None
        return find_area.by_both(screen[None], screen, {})[0]

    rules, _ = find_area.by_rules(screen[None], screen, {})
    assert not area_pixels(rules, SCREEN)[scan].any()
    assert is_right(proposed(scan, 0.7), scan)
    assert proposed(scan, 0.3) == rules  # here it is guessing
    assert proposed(area_pixels(rules, SCREEN), 0.7) == rules
    monkeypatch.setattr(find_area, "MODEL", MODEL.with_name("missing.onnx"))
    assert find_area.by_both(screen[None], screen, {})[0] == rules


def test_areas_are_the_same_if_their_borders_are_close():
    square = area_pixels(rectangle_corners(100, 100, 300, 300), (400, 400))
    assert not are_apart(square, square)
    assert not are_apart(square, area_pixels(rectangle_corners(100, 100, 308, 300), (400, 400)))
    for right in (309, 291):  # one more than 2 % of the width
        assert are_apart(square, area_pixels(rectangle_corners(100, 100, right, 300), (400, 400)))
    assert are_apart(square, np.zeros_like(square)) and are_apart(np.zeros_like(square), square)


# What is proposed


@pytest.fixture
def scans(tmp_path: Path) -> Path:
    """A folder with a fan that is easy to find, and one with a dark side, where the rules fail."""
    folder = tmp_path / "scans"
    folder.mkdir()
    cv2.imwrite(str(folder / "a.png"), on_screen(CURVED))
    cv2.imwrite(str(folder / "b.png"), on_screen(CURVED, dark=0.25))
    return folder


def test_the_network_proposes_the_area_and_without_it_the_rules_do(scans, monkeypatch):
    truth = render_fan(CURVED, SCREEN)
    session = load_files(scans)
    assert all(is_right(item.corners, truth) and not item.notes and item.status == TO_REVIEW for item in session.items)
    monkeypatch.setattr(find_area, "MODEL", MODEL.with_name("missing.onnx"))
    session = load_files(scans)
    assert [is_right(item.corners, truth) for item in session.items] == [True, False]
    session.remember_decisions()
    monkeypatch.undo()
    assert is_right(load_files(scans).items[1].corners, truth)  # what was found without it is not the last word


@pytest.mark.parametrize("left", [0, 100_000], ids=["an empty file", "the first part of the file"])
def test_a_damaged_network_is_like_a_missing_one_and_the_folder_says_so(left, scans, monkeypatch, tmp_path):
    """Each scan was reported as a file that may be damaged, although it was the program that was."""
    damaged = tmp_path / "damaged.onnx"
    damaged.write_bytes(MODEL.read_bytes()[:left])
    assert NO_REGION_NETWORK not in load_files(scans).notes
    for missing in (damaged, MODEL.with_name("missing.onnx")):
        monkeypatch.setattr(find_area, "MODEL", missing)
        session = load_files(scans)
        assert [item.undecided for item in session.items] == [False, False] and not session.problems
        assert NO_REGION_NETWORK in session.notes and NO_TEXT_NETWORK not in session.notes
        assert find_area.in_layout(on_screen(CURVED), upside_down=False, two=False) is None


def test_without_the_network_for_text_no_file_can_be_approved_and_the_folder_says_why(scans, monkeypatch, tmp_path):
    damaged = tmp_path / "damaged.onnx"
    damaged.write_bytes(text_search.MODEL.read_bytes()[:100_000])
    for missing in (damaged, MODEL.with_name("missing.onnx")):
        monkeypatch.setattr(text_search, "MODEL", missing)
        session = load_files(scans)
        assert [item.search for item in session.items] == [FAILED, FAILED] and NO_TEXT_NETWORK in session.notes
        with pytest.raises(DataError, match="Text detection failed"):
            session.approve(0)


def test_the_threads_of_opencv_change_no_result():
    """They share the work on one picture where there are four cores or more. What is found must not depend on that."""
    screen, before, found = on_screen(CURVED), cv2.getNumThreads(), []
    try:
        for threads in (0, 4):
            cv2.setNumThreads(threads)
            found.append((find_area.area_map(screen)[0].tobytes(), by_network(screen), text_search.text_boxes(screen)))
    finally:
        cv2.setNumThreads(before)
    assert found[0] == found[1] and found[0][1] and found[0][2]


def test_a_person_corrects_a_stretched_file_like_any_other(tmp_path):
    made = synthetic.gallbladder()
    width = round(made.frames.shape[2] * 0.78)
    screen, truth = (
        cv2.resize(each.astype(np.uint8), (width, made.frames.shape[1])) for each in (made.frames[0], made.picture)
    )
    cv2.imwrite(str(tmp_path / "a.png"), screen)
    session = load_files(tmp_path)
    session.remember_decisions()
    [item] = session.items
    found = item.corners
    assert is_right(found, truth > 0) and found[STRETCH][0] == pytest.approx(0.78, abs=0.03)
    assert item.fan is None  # its beams are not equally long, so nothing may be computed along them
    session.set_shape(0, RECTANGLE)
    assert STRETCH not in item.corners
    session.set_shape(0, FAN)
    assert item.corners == found
    x, y = found["lower_right"]
    session.set_corners(0, item.moved("lower_right", x + 12, y + 9))
    assert item.corners[STRETCH] == found[STRETCH] and item.corners["lower_right"] == (x + 12, y + 9)
    session.approve(0)
    again = load_files(tmp_path)
    again.remember_decisions()
    assert again.items[0].corners == item.corners and again.items[0].status == APPROVED


def test_the_rules_are_not_asked_where_the_network_found_something(scans, monkeypatch):
    monkeypatch.setattr(find_area, "by_rules", lambda *_: pytest.fail("This takes time for nothing"))
    assert len(load_files(scans).items) == 2


def test_where_nothing_is_found_a_person_chooses(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros(SCREEN, np.uint8))
    [item] = load_files(tmp_path).items
    assert item.undecided and CHOOSE in item.notes


def test_a_whole_screen_full_of_text_is_never_proposed():
    tissue = cv2.GaussianBlur(np.random.default_rng(0).normal(120, 90, SCREEN).astype(np.float32), (0, 0), 1.5)
    tissue = np.clip(tissue, 20, 250).astype(np.uint8)
    texts = {(10, 20 + 40 * i, 90, 34 + 40 * i): [0] for i in range(6)}
    assert find_area.by_rules(tissue[None], tissue, dict(list(texts.items())[:2])) == (None, True)
    assert find_area.by_rules(tissue[None], tissue, texts) == (None, False)


def test_a_file_that_is_nothing_but_the_picture_stays_whole(tmp_path):
    tissue = cv2.GaussianBlur(np.random.default_rng(0).normal(120, 90, SCREEN).astype(np.float32), (0, 0), 1.5)
    cv2.imwrite(str(tmp_path / "a.png"), np.clip(tissue, 20, 250))
    [item] = load_files(tmp_path).items
    assert item.area_shape == WHOLE and not item.undecided


def test_a_pointed_fan_is_proposed_as_one(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), on_screen(SHAPES["pointed"]))
    assert load_files(tmp_path).items[0].area_shape == POINTED


def test_an_area_from_slicer_ultrasound_comes_first(scans):
    sides = {"rectangle_left": 100, "rectangle_right": 500, "rectangle_top": 90, "rectangle_bottom": 400}
    (scans / "b.json").write_text(json.dumps({"mask_type": "rectangle", **sides}))
    item = next(item for item in load_files(scans).items if item.source.name == "b.png")
    assert item.corners["upper_left"] == (100, 90)


def test_the_next_start_searches_nothing_and_keeps_what_a_person_decided(scans, monkeypatch):
    session = load_files(scans)
    session.remember_decisions()
    session.set_corners(1, rectangle_corners(100, 90, 500, 400))
    session.approve(1)
    saved = scans / PRIVATE_FOLDER / DECISIONS_FILE
    decisions = json.loads(saved.read_text())
    for decision in decisions.values():  # an earlier version proposed two areas
        decision["other"] = decision["corners"]
    saved.write_text(json.dumps(decisions))
    monkeypatch.setattr(find_area, "by_network", lambda _: pytest.fail("The files were searched before"))
    again = load_files(scans)
    assert again.items[1].corners != session.items[1].corners  # as found, until the decisions are read
    again.remember_decisions()
    for old, new in zip(session.items, again.items):
        assert (new.corners, new.status) == (old.corners, old.status)
    assert again.items[1].status == APPROVED

"""The labels that a sonographer typed on the picture are compared with a list, and nothing else can result."""

import cv2
import numpy as np
import pytest

from ultrasound_deidentification import label_reader

ZONES = ["R1", "R2", "R3", "R4", "L1", "L2", "L3", "L4", "R4V", "Valsalva", "Rest", "Right kidney"]


def typed(*lines: str, height: int = 34, ink: int = 230) -> np.ndarray:
    """A place with text, as `crop_of` gives it."""
    picture = np.zeros((height * len(lines), 40 + 20 * max(map(len, lines))), np.uint8)
    for number, line in enumerate(lines, 1):
        cv2.putText(picture, line, (10, height * number - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink, 2, cv2.LINE_AA)
    return picture


def all_of(*texts: str, labels=ZONES) -> list:
    return label_reader.best_match(label_reader.read([typed(text) for text in texts]), labels)


def test_the_network_is_there():
    assert label_reader.is_usable()


@pytest.mark.parametrize("text", ["R1", "r1", "R 1", "R-1", "Rt 1", "RT1", "Right 1"])
def test_a_label_is_found_in_every_spelling(text):
    assert all_of(text) == ["R1"]
    assert label_reader.tidy(text) == "R1"


@pytest.mark.parametrize("text", ["R12", "R5", "R1.2", "Karl Rest", "1.4 cm", "11", "R1 R2", "JOHN DOE", "12 Dec 1961"])
def test_no_label_is_suggested_for_another_text(text):
    assert all_of(text) == [None]


def test_only_labels_of_the_list_as_the_person_wrote_them():
    assert all_of("VALSALVA", "rt kidney") == ["Valsalva", "Right kidney"]
    assert all_of("VALSALVA", labels=["valsalva"]) == ["valsalva"]
    assert all_of("R1", labels=[]) == [None]
    assert all_of("R1", labels=["", "  ", "肺", "?"]) == [None]
    assert label_reader.best_match([], ZONES) == []


def test_the_opposite_is_never_suggested():
    """A label that ends another one says nothing if the word before it was not understood."""
    labels = ["Free fluid", "No free fluid", "RUQ"]
    places = [
        typed(text) for text in ("No free fluid", "Free fluid", "RUQ free fluid", "N0t free fluid", "RUQ no free fluid")
    ]
    found = label_reader.labels_in(label_reader.read(places), labels)
    assert found == [["No free fluid"], ["Free fluid"], ["RUQ", "Free fluid"], [], ["RUQ", "No free fluid"]]
    assert label_reader.labels_in(label_reader.read(places[3:4]), ["Free fluid"]) == [["Free fluid"]]


def test_common_other_forms_of_a_word():
    labels = ["SAG", "TRANS", "GB", "FV prox"]
    places = [typed(text) for text in ("GALLBLADDER TRV", "Sagittal", "FV proximal", "Transverse")]
    found = label_reader.labels_in(label_reader.read(places), labels)
    assert found == [["GB", "TRANS"], ["SAG"], ["FV prox"], ["TRANS"]]
    # A form that is a label of its own stays one
    assert label_reader.labels_in(label_reader.read(places[3:]), ["TRANS", "Transverse"]) == [["Transverse"]]


def test_the_labels_within_a_line_and_in_several_lines():
    labels = ["Right", "Left", "Long", "Trans", "Liver", "Kidney", "Left kidney"]
    places = [typed("Right Long Liver"), typed("LT KIDNEY", "TRANS"), typed("Longer"), typed("A 7")]
    readings = label_reader.read(places)
    assert label_reader.labels_in(readings, labels) == [["Right", "Long", "Liver"], ["Left kidney", "Trans"], [], []]


@pytest.mark.parametrize("text", ["12", "l2", "1 2", "1.2"])
def test_a_number_of_the_depth_scale_is_no_zone_and_a_small_l_looks_like_a_1(text):
    assert all_of(text) == [None]
    assert all_of("L2") == ["L2"]


@pytest.mark.parametrize("line", ["LUNG R1", "RT ANT R1 SUP", "R1 DEEP BREATH", "R1  C5-1"])
def test_a_label_is_found_as_a_word_of_a_longer_line(line):
    assert label_reader.labels_in(label_reader.read([typed(line)]), ZONES) == [["R1"]]


@pytest.mark.parametrize("line", ["L1 2.31 cm", "R12 SUP", "L12-3", "9L-D", "MI 1.2", "1 L 2.3 cm", "LONGER"])
def test_measured_lines_and_probes_are_no_labels(line):
    assert label_reader.labels_in(label_reader.read([typed(line)]), [*ZONES, "Long"]) == [[]]


def test_a_very_long_line_is_read_from_its_start():
    line = "R1 " + "DEEP BREATH AND " * 6
    assert label_reader.labels_in(label_reader.read([typed(line)]), ZONES) == [["R1"]]


def test_dark_letters_and_empty_places():
    readings = label_reader.read([255 - typed("R3"), np.zeros((30, 60), np.uint8), np.zeros((3, 2), np.uint8)])
    assert label_reader.best_match(readings, ZONES) == ["R3", None, None]


def test_a_place_is_cut_out_of_a_frame_in_color():
    frame = np.zeros((90, 200, 3), np.uint8)
    frame[20:54, 30:100, 1] = typed("R4")[:, :70]
    crop = label_reader.crop_of(frame, (30, 20, 100, 54))
    assert crop.shape == (34, 70) and crop.dtype == np.uint8 and crop.max() == 230
    assert label_reader.best_match(label_reader.read([crop]), ZONES) == ["R4"]


@pytest.mark.parametrize(("one", "other"), [("10:00", "1000"), ("1.2", "12"), ("Comp +", "Comp"), ("R1", "L1")])
def test_different_labels_stay_different(one, other):
    assert label_reader.tidy(one) != label_reader.tidy(other)

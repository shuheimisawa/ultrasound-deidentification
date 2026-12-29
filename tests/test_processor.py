"""OpenVINO may only make the search on the processor faster. With whatever goes wrong there, OpenCV does the work."""

import subprocess
import sys
import types
from importlib.util import find_spec

import cv2
import numpy as np
import pytest

from ultrasound_deidentification import graphics, processor, text_search

needs_it = pytest.mark.skipif(find_spec("openvino") is None, reason="there is no OpenVINO for this system")


@pytest.fixture(autouse=True)
def anew(monkeypatch):
    monkeypatch.setattr(processor, "_ready", {})
    monkeypatch.setattr(processor, "_is_off", False)
    monkeypatch.setattr(graphics, "_is_off", True)  # this computer can have a card


class OpenCV:
    """In place of OpenVINO: OpenCV, whose answer `changed` can change."""

    changed = staticmethod(lambda found: found)
    settings, asked = None, 0

    def read_model(self, content):
        return cv2.dnn.readNetFromONNX(np.frombuffer(content, np.uint8))

    def compile_model(self, network, device, settings):
        assert device == "CPU"
        OpenCV.settings = settings
        return types.SimpleNamespace(create_infer_request=lambda: Request(network), output=lambda number: number)


class Request:
    def __init__(self, network):
        self.network = network

    def infer(self, pictures):
        OpenCV.asked += 1
        self.network.setInput(pictures[0])
        return [OpenCV.changed(self.network.forward().copy())]


@pytest.fixture
def package(monkeypatch):
    package = types.ModuleType("openvino")
    package.__spec__ = types.SimpleNamespace(name="openvino")
    package.Core = OpenCV
    monkeypatch.setitem(sys.modules, "openvino", package)
    monkeypatch.setattr(OpenCV, "asked", 0)
    monkeypatch.setattr(OpenCV, "changed", staticmethod(lambda found: found))


def frames():
    drawn = np.random.default_rng(1).integers(0, 30, (3, 300, 400), np.uint8)
    for number, frame in enumerate(drawn):
        cv2.putText(frame, f"TESTCASE {number}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, 200, 2)
        cv2.putText(frame, "01.02.1903", (150, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 90, 1)
    return drawn


def found_by_opencv():
    processor.turn_off()
    return text_search.text_in_frames(frames())


@needs_it
def test_it_finds_the_same_text():
    found = text_search.text_in_frames(frames())
    assert processor._ready, "OpenVINO was not used"
    assert found
    assert found == found_by_opencv()


@needs_it
def test_its_usage_reports_are_never_loaded():
    code = (
        "import sys, numpy as np; from ultrasound_deidentification import graphics, processor, text_search\n"
        "graphics._is_off = True; text_search.text_in_frames(np.zeros((1, 200, 300), np.uint8))\n"
        "assert processor._ready\n"
        "assert not [name for name, module in sys.modules.items() if 'openvino_telemetry' in name and module]"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_it_is_asked_if_there_is_no_graphics_card(package):
    assert text_search.text_in_frames(frames()) == found_by_opencv()
    assert OpenCV.asked > 1  # not only for the example
    assert OpenCV.settings["INFERENCE_PRECISION_HINT"] == "f32"


@pytest.mark.parametrize("factor", [0.9, 0, np.nan])
def test_it_is_not_used_if_it_gives_other_scores(package, monkeypatch, factor):
    monkeypatch.setattr(OpenCV, "changed", staticmethod(lambda found: found * factor))
    found = text_search.text_in_frames(frames())
    assert OpenCV.asked == 1, "it was used after the example"
    assert found == found_by_opencv()


def test_opencv_goes_on_after_an_error_in_the_middle(package, monkeypatch):
    def fails_later(found):
        if OpenCV.asked > 2:
            raise RuntimeError("no memory left")
        return found

    monkeypatch.setattr(OpenCV, "changed", staticmethod(fails_later))
    found = text_search.text_in_frames(frames())
    assert OpenCV.asked == 3, "it was asked again after the error"
    assert found == found_by_opencv()


def test_opencv_goes_on_after_a_score_that_is_no_number(package, monkeypatch):
    monkeypatch.setattr(OpenCV, "changed", staticmethod(lambda found: found if OpenCV.asked < 3 else found * np.nan))
    found = text_search.text_in_frames(frames())
    assert OpenCV.asked == 3
    assert found == found_by_opencv()


def test_without_the_package_opencv_does_it(monkeypatch):
    monkeypatch.setattr(processor, "find_spec", lambda name: None)
    found = text_search.text_in_frames(frames())
    assert not processor._ready
    assert found == found_by_opencv()


def test_large_pictures_are_left_to_opencv(package):
    side = int((processor.LARGE / text_search.PLANES) ** 0.5) + 32
    large = np.zeros((1, text_search.PLANES, side, side), np.float32)
    assert processor.run(text_search.MODEL, large, lambda: pytest.fail("it was loaded")) is None
